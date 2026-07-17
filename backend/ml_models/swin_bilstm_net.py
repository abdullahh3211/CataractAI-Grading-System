"""Swin Transformer + BiLSTM + temporal attention + classifier.

Backbone is either **timm** ``swin_tiny_patch4_window7_224`` or **torchvision** ``swin_t``
(both 768-d pooled embeddings). Variant is chosen automatically from checkpoint keys
(``layers.*`` vs ``features.*``).

Architecture matches clinical training stack:
  (B,12,3,224,224) → flatten batch*time → Swin → (B,12,768) → BiLSTM → (B,12,512)
  → attn: Sequential(Linear→Tanh→Linear) scores → softmax over time → weighted pool → (B,512)
  → norm (LayerNorm) → fc → logits (B,4).

Module names MUST match checkpoints: ``attn``, ``norm``, ``fc`` (not ``attention`` / ``head``).
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Literal

import timm
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Swin-Tiny patch4 window7 @224 — global pooled embedding dim (timm).
SWIN_TINY_FEATURE_DIM = 768
BACKBONE_NAME = "swin_tiny_patch4_window7_224"
BackboneVariant = Literal["timm", "torchvision"]
LSTM_HIDDEN = 256
LSTM_LAYERS = 2
LSTM_DROPOUT = 0.4
ATTN_HIDDEN = 128


def _strip_outer_wrappers(sd: dict[str, Any]) -> dict[str, Any]:
    """Strip uniform ``module.`` / ``model.`` prefixes (DDP / Lightning-style saves)."""

    out = dict(sd)
    changed = True
    while changed:
        changed = False
        keys = [k for k in out if isinstance(k, str)]
        if not keys:
            break
        if all(k.startswith("module.") for k in keys):
            out = {k[7:]: v for k, v in out.items()}
            changed = True
            continue
        if all(k.startswith("model.") for k in keys):
            out = {k[6:]: v for k, v in out.items()}
            changed = True
            continue
    return out


class TorchVisionSwinEmbedding(nn.Module):
    """torchvision ``swin_t`` trunk → pooled 768-d embedding (matches timm contract)."""

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import swin_t

        self.net = swin_t(weights=None)

    @property
    def num_features(self) -> int:
        return SWIN_TINY_FEATURE_DIM

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net.features(x)
        feat = self.net.norm(feat)
        feat = self.net.avgpool(feat.transpose(1, 3))
        return torch.flatten(feat, 1)


def infer_swin_backbone_variant(sd: dict[str, Any]) -> BackboneVariant:
    """
    Decide timm vs torchvision **only** from Swin tensor key structure (no ``backbone.`` / ``net.`` heuristics).

    - **torchvision**: any key uses ``features.*`` namespace.
    - **timm**: presence of ``patch_embed`` and ``layers.0.blocks`` in key strings.
    """

    keys = [k for k in sd if isinstance(k, str)]
    if not keys:
        raise TypeError("infer_swin_backbone_variant: empty state_dict")

    tv = any(k.startswith("features.") or ".features." in k for k in keys)
    timm_marker = any("patch_embed" in k for k in keys) and any("layers.0.blocks" in k for k in keys)

    if tv and timm_marker:
        raise TypeError(
            "infer_swin_backbone_variant: checkpoint mixes torchvision features.* and timm patch_embed/layers.0.blocks",
        )
    if tv:
        return "torchvision"
    if timm_marker:
        return "timm"
    raise TypeError(
        "infer_swin_backbone_variant: cannot infer variant — need features.* (torchvision) or "
        "patch_embed + layers.0.blocks (timm); "
        f"sample_keys={sorted(keys)[:40]!r}",
    )


def infer_variant_from_swin_blob(blob: Any) -> BackboneVariant:
    """Infer backbone layout from ``torch.load`` output for ``swin_transformer.pt``."""

    if isinstance(blob, nn.Module):
        return infer_swin_backbone_variant(blob.state_dict())
    if isinstance(blob, dict):
        try:
            inner = _extract_state_dict(blob)
        except TypeError:
            if blob and all(isinstance(k, str) for k in blob):
                inner = blob
            else:
                sample = sorted(str(k) for k in blob.keys())[:40]
                raise TypeError(
                    "infer_variant_from_swin_blob: cannot resolve backbone keys in checkpoint dict "
                    f"(sample_keys={sample!r})",
                ) from None
        return infer_swin_backbone_variant(inner)
    raise TypeError(f"infer_variant_from_swin_blob: expected dict or nn.Module, got {type(blob)}")


def load_torchvision_swin_into_embedding(embedding: TorchVisionSwinEmbedding, sd_raw: dict[str, Any]) -> None:
    """Load ``features.*`` + ``norm.*`` tensors into ``embedding.net`` (ImageNet head ignored)."""

    sd = _strip_outer_wrappers(dict(sd_raw))
    flattened: dict[str, Any] = {}
    for k, v in sd.items():
        if not isinstance(k, str):
            continue
        nk = k[len("backbone.") :] if k.startswith("backbone.") else k
        if nk.startswith("net."):
            nk = nk[len("net.") :]
        flattened[nk] = v

    net = embedding.net
    need = {k for k in net.state_dict().keys() if k.startswith(("features.", "norm."))}
    got = {k: v for k, v in flattened.items() if k.startswith(("features.", "norm."))}

    if need != set(got.keys()):
        logger.error(
            "TORCHVISION_SWIN_KEY_MISMATCH missing=%s unexpected=%s ckpt_sample=%s",
            sorted(need - set(got.keys()))[:48],
            sorted(set(got.keys()) - need)[:48],
            sorted(got.keys())[:48],
        )
        raise RuntimeError(
            "torchvision Swin checkpoint keys do not match torchvision.models.swin_t "
            "(expected features.* + norm.* tensors only). Export backbone weights accordingly.",
        )

    incomp = net.load_state_dict(got, strict=False)
    stray_missing = [k for k in incomp.missing_keys if k.startswith(("features.", "norm."))]
    if stray_missing:
        raise RuntimeError(f"torchvision Swin strict subset load failed missing backbone keys={stray_missing[:24]!r}")
    logger.info("Loaded torchvision Swin-T backbone weights (%d tensors).", len(got))


class CataractSwinBiLSTM(nn.Module):
    """Patch sequence → Swin embeddings → BiLSTM → temporal attention → classifier."""

    def __init__(
        self,
        num_classes: int = 4,
        lstm_hidden: int = LSTM_HIDDEN,
        lstm_layers: int = LSTM_LAYERS,
        backbone_name: str = BACKBONE_NAME,
        dropout: float = LSTM_DROPOUT,
        *,
        pretrained_backbone: bool = False,
        backbone_variant: BackboneVariant = "timm",
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone_variant: BackboneVariant = backbone_variant

        if backbone_variant == "torchvision":
            self.backbone = TorchVisionSwinEmbedding()
        elif backbone_variant == "timm":
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained_backbone,
                num_classes=0,
                global_pool="avg",
            )
        else:
            raise ValueError(f"Unknown backbone_variant={backbone_variant!r}")

        feat_dim = int(self.backbone.num_features)
        if feat_dim != SWIN_TINY_FEATURE_DIM:
            raise RuntimeError(
                f"Expected Swin-T backbone dim {SWIN_TINY_FEATURE_DIM}, got {feat_dim} for {backbone_name}",
            )
        self.feat_dim = feat_dim

        lstm_input_dim = feat_dim
        lstm_out_dim = lstm_hidden * 2
        self.lstm = nn.LSTM(
            lstm_input_dim,
            lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # Names aligned with training exports (transformer_lstm.pt): attn.*, norm.*, fc.*
        self.attn = nn.Sequential(
            nn.Linear(lstm_out_dim, ATTN_HIDDEN),
            nn.Tanh(),
            nn.Linear(ATTN_HIDDEN, 1),
        )
        self.norm = nn.LayerNorm(lstm_out_dim)
        self.dropout_fc = nn.Dropout(0.35)
        self.fc = nn.Linear(lstm_out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, 3, H, W) with T=12, H=W=224 for trained checkpoints.

        Validates Swin output layout (B, T, 768) before pooling (clinical guardrail).
        """
        if x.dim() != 5:
            raise ValueError(f"Expected (B,T,3,H,W) got {tuple(x.shape)}")
        b, t, c, h, w = x.shape
        if t != 12:
            raise RuntimeError(f"Swin-BiLSTM (LOCKED): expected T=12 time steps, got {t}")

        xx = x.reshape(b * t, c, h, w)
        feats = self.backbone(xx)
        feats = feats.view(b, t, -1)

        if feats.shape != (b, t, self.feat_dim):
            raise RuntimeError(
                f"Swin-BiLSTM (LOCKED): invalid Swin embedding shape {tuple(feats.shape)}, "
                f"expected ({b}, {t}, {self.feat_dim})",
            )

        y, _ = self.lstm(feats)
        lstm_out_dim = self.lstm.hidden_size * (2 if self.lstm.bidirectional else 1)
        if y.shape != (b, t, lstm_out_dim):
            raise RuntimeError(
                f"Swin-BiLSTM (LOCKED): invalid BiLSTM output shape {tuple(y.shape)}, "
                f"expected ({b}, {t}, {lstm_out_dim})",
            )

        scores = self.attn(y).squeeze(-1)
        scores = scores / (lstm_out_dim ** 0.5)
        weights = torch.softmax(scores, dim=1)
        wsum = weights.sum(dim=1)
        if not torch.allclose(wsum, torch.ones_like(wsum), atol=1e-4, rtol=1e-5):
            raise RuntimeError(
                f"Swin-BiLSTM (LOCKED): temporal softmax weights must sum to 1 on dim=1, got {wsum.detach().cpu().tolist()}",
            )

        pooled = (weights.unsqueeze(-1) * y).sum(dim=1)
        pooled = self.norm(pooled)
        pooled = self.dropout_fc(pooled)
        logits = self.fc(pooled)

        if getattr(self, "_collect_pipeline_debug", False):
            eps = 1e-12
            ent_t = -(weights * (weights.clamp(min=eps).log())).sum(dim=1)
            self._pipeline_debug_snapshot = {
                "swin_feat_mean": float(feats.detach().mean().cpu()),
                "swin_feat_std": float(feats.detach().std(unbiased=False).cpu()),
                "lstm_out_var": float(y.detach().var(unbiased=False).cpu()),
                "attention_entropy_mean": float(ent_t.detach().mean().cpu()),
                "logits": [float(x) for x in logits.detach().cpu().reshape(-1).tolist()],
            }
            delattr(self, "_collect_pipeline_debug")

        return logits


def _extract_state_dict(blob: Any) -> dict[str, Any]:
    """
    Resolve weights from a ``torch.load`` checkpoint.

    Training exports commonly wrap weights as ``{"model_state_dict": ..., "num_classes": ...}``.
    That key is preferred (clinical contract); then other common names; then a flat ``state_dict``.
    """
    if not isinstance(blob, dict):
        raise TypeError(f"Checkpoint must be a dict with model_state_dict or a flat state_dict, got {type(blob)}")

    if "model_state_dict" in blob:
        msd = blob["model_state_dict"]
        if not isinstance(msd, dict):
            raise TypeError(f"model_state_dict must be a dict, got {type(msd).__name__}")
        if not msd:
            raise TypeError("model_state_dict is empty")
        if not _values_look_like_tensors(msd):
            raise TypeError("model_state_dict contains no torch.Tensor parameters")
        return msd

    for key in ("state_dict", "model_state", "weights", "net"):
        inner = blob.get(key)
        if isinstance(inner, dict) and inner and _values_look_like_tensors(inner):
            return inner

    tensor_map = {k: v for k, v in blob.items() if isinstance(k, str) and _is_tensor_like(v)}
    if tensor_map:
        return tensor_map

    keys = list(blob.keys())
    raise TypeError(
        "Cannot extract weight tensors from checkpoint dict "
        f"(no model_state_dict / state_dict / flat tensors). Top-level keys (first 40): {keys[:40]!r}"
    )


def _is_tensor_like(v: Any) -> bool:
    return isinstance(v, torch.Tensor)


def _values_look_like_tensors(d: dict[str, Any]) -> bool:
    for v in d.values():
        if _is_tensor_like(v):
            return True
    return False


def canonicalize_cataract_checkpoint_keys(sd: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """
    Align legacy training names with ``CataractSwinBiLSTM`` modules:

    - ``attention.*`` / ``attn.*`` → ``attn.*``
    - ``layer_norm.*`` / ``norm.*`` → ``norm.*``
    - ``classifier.*`` / ``head.*`` / ``fc.*`` → ``fc.*``
    - ``lstm.*`` normalized to ``lstm.*``

    Raises if two source keys collapse to the same target (no silent merges).
    """

    KEY_MAP = {
        "attention.": "attn.",
        "attn.": "attn.",
        "layer_norm.": "norm.",
        "norm.": "norm.",
        "classifier.": "fc.",
        "head.": "fc.",
        "fc.": "fc.",
        "lstm.": "lstm.",
    }

    log: list[str] = []
    out: dict[str, Any] = {}
    for k, v in sd.items():
        if not isinstance(k, str):
            raise TypeError(f"state_dict keys must be str, got {type(k).__name__}")
        nk = k
        for old, new in KEY_MAP.items():
            if nk.startswith(old):
                nk = new + nk[len(old) :]
                if nk != k:
                    log.append(f"{k}→{nk}")
                break
        if nk in out:
            raise RuntimeError(
                "canonicalize_cataract_checkpoint_keys: collision — "
                f"duplicate target {nk!r} while merging checkpoint (second source key {k!r}).",
            )
        out[nk] = v
    return out, log


def _strip_prefix_keys(sd: dict[str, Any], prefixes: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sd.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p) :]
                break
        out[nk] = v
    return out


_PREFIX_TRIES: tuple[tuple[str, ...], ...] = (
    (),
    ("module.",),
    ("model.",),
    ("swin.",),
)


def _diagnose_load_keys(module: nn.Module, candidate: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Non-destructive probe (deepcopy): lists missing / unexpected keys vs candidate."""
    probe = copy.deepcopy(module)
    incompatible = probe.load_state_dict(candidate, strict=False)
    return sorted(incompatible.missing_keys), sorted(incompatible.unexpected_keys)


def _log_strict_load_diagnosis(
    label: str,
    sd: dict[str, Any],
    module: nn.Module,
    candidate: dict[str, Any],
    prefixes: tuple[str, ...],
) -> tuple[list[str], list[str]]:
    """Log checkpoint vs model keys and return missing/unexpected for candidate."""
    missing, unexpected = _diagnose_load_keys(module, candidate)
    ck_sorted = sorted(sd.keys())
    md_sorted = sorted(module.state_dict().keys())
    logger.error("%s STRICT_LOAD_DIAG prefix=%r checkpoint_keys_sample[:80]=%s", label, prefixes, ck_sorted[:80])
    logger.error("%s STRICT_LOAD_DIAG prefix=%r model_state_dict_keys_sample[:80]=%s", label, prefixes, md_sorted[:80])
    logger.error("%s STRICT_LOAD_DIAG prefix=%r missing_keys (%d): %s", label, prefixes, len(missing), missing[:256])
    logger.error("%s STRICT_LOAD_DIAG prefix=%r unexpected_keys (%d): %s", label, prefixes, len(unexpected), unexpected[:256])
    return missing, unexpected


def load_state_dict_from_checkpoint_strict(module: nn.Module, source: Path | dict[str, Any] | str, label: str) -> None:
    """
    Load weights with ``strict=True`` after optional single-level prefix alignment.

    Allowed checkpoint key spaces: as stored, or uniform ``module.`` / ``model.`` / ``swin.`` prefixes
    (then canonical head renames). No other prefix fallbacks.
    """
    if isinstance(source, dict):
        sd = source
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"{label}: missing file {path}")
        try:
            blob = torch.load(path, map_location=torch.device("cpu"), weights_only=False)
        except TypeError:
            blob = torch.load(path, map_location=torch.device("cpu"))
        if isinstance(blob, dict):
            logger.info("%s: loaded checkpoint keys (sample): %s", label, list(blob.keys())[:20])
        sd = _extract_state_dict(blob)

    if isinstance(sd, str):
        raise TypeError("Checkpoint loader received raw string instead of loaded dict/module")
    if not isinstance(sd, dict):
        raise TypeError(f"{label}: checkpoint state must be dict, got {type(sd).__name__}")

    ck_sorted = sorted(sd.keys())
    md_sorted = sorted(module.state_dict().keys())
    logger.info("%s CHECKPOINT_KEY_SAMPLE[:50]=%s", label, ck_sorted[:50])
    logger.info("%s MODEL_STATE_KEY_SAMPLE[:50]=%s", label, md_sorted[:50])

    frozen = copy.deepcopy(module.state_dict())
    errors: list[str] = []
    last_missing: list[str] = []
    last_unexpected: list[str] = []
    last_prefixes: tuple[str, ...] = ()

    for prefixes in _PREFIX_TRIES:
        stripped = _strip_prefix_keys(sd, prefixes) if prefixes else sd
        candidate, canon_log = canonicalize_cataract_checkpoint_keys(stripped)
        if canon_log:
            logger.info(
                "%s canonical_rename prefix=%r count=%s sample=%s",
                label,
                prefixes,
                len(canon_log),
                canon_log[:40],
            )
        module.load_state_dict(frozen)
        try:
            module.load_state_dict(candidate, strict=True)
            logger.info("%s: strict load OK (prefix=%s)", label, prefixes or ())
            return
        except RuntimeError as exc:
            errors.append(f"prefix={prefixes!r}: {exc}")
            try:
                missing, unexpected = _log_strict_load_diagnosis(label, sd, module, candidate, prefixes)
                last_missing, last_unexpected = missing, unexpected
                last_prefixes = prefixes
            except Exception as diag_exc:  # pragma: no cover
                last_missing, last_unexpected = [], []
                last_prefixes = prefixes
                errors.append(f"prefix={prefixes!r}: diagnose_failed={diag_exc!r}")

    sample_ckpt = sorted(sd.keys())[:48]

    if last_missing or last_unexpected:
        logger.error(
            "%s FINAL strict load failure last_prefix=%r missing_keys=%r unexpected_keys=%r",
            label,
            last_prefixes,
            last_missing[:128],
            last_unexpected[:128],
        )

    raise RuntimeError(
        f"{label}: strict state_dict load failed — no prefix matched after canonicalization. "
        f"last_prefix={last_prefixes!r}; missing_keys({len(last_missing)})={last_missing[:96]!r}; "
        f"unexpected_keys({len(last_unexpected)})={last_unexpected[:96]!r}; "
        f"checkpoint_key_sample={sample_ckpt!r}; model_key_sample={md_sorted[:48]!r}. "
        f"Attempt_errors={' | '.join(errors)}",
    )


__all__ = [
    "ATTN_HIDDEN",
    "BACKBONE_NAME",
    "BackboneVariant",
    "CataractSwinBiLSTM",
    "LSTM_DROPOUT",
    "LSTM_HIDDEN",
    "LSTM_LAYERS",
    "SWIN_TINY_FEATURE_DIM",
    "TorchVisionSwinEmbedding",
    "canonicalize_cataract_checkpoint_keys",
    "infer_swin_backbone_variant",
    "infer_variant_from_swin_blob",
    "load_state_dict_from_checkpoint_strict",
    "load_torchvision_swin_into_embedding",
    "_extract_state_dict",
]
