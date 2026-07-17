"""Load Swin + BiLSTM bundle from `ml_models/checkpoints/` — Swin–BiLSTM only (no legacy fallbacks)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ml_models.retinal_preprocess import load_class_names, load_preprocessing_config
from ml_models.swin_bilstm_net import (
    CataractSwinBiLSTM,
    TorchVisionSwinEmbedding,
    _extract_state_dict,
    canonicalize_cataract_checkpoint_keys,
    infer_swin_backbone_variant,
    infer_variant_from_swin_blob,
    load_state_dict_from_checkpoint_strict,
    load_torchvision_swin_into_embedding,
)

logger = logging.getLogger(__name__)


def _production_loading_strict() -> bool:
    """When true (``ML_MODELS_PRODUCTION_LOADING=1``): disallow string path indirection in Swin checkpoints."""

    return os.environ.get("ML_MODELS_PRODUCTION_LOADING", "").strip().lower() in ("1", "true", "yes", "on")


def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location=torch.device("cpu"), weights_only=False)
    except TypeError:
        return torch.load(path, map_location=torch.device("cpu"))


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


_HEAD_KEY_PREFIXES: tuple[str, ...] = ("lstm.", "attn.", "norm.", "fc.")


def _head_param_keys(model: nn.Module) -> list[str]:
    """Strict split-merge head keys only (``lstm.``, ``attn.``, ``norm.``, ``fc.``)."""

    return [k for k in model.state_dict().keys() if k.startswith(_HEAD_KEY_PREFIXES)]


def _backbone_inner_state(backbone: nn.Module, sd_raw: dict[str, Any]) -> dict[str, Any]:
    """
    Map a Swin checkpoint dict to keys accepted by ``backbone.load_state_dict``.

    Training exports often prefix weights with ``backbone.`` while ``model.backbone`` expects
    inner keys such as ``layers.*``, ``norm.*``, ``patch_embed.*``.

    Supports:
    - backbone-only tensors (inner keys already match timm)
    - uniform ``backbone.*`` prefix on all keys
    - **composite** checkpoints mixing ``backbone.*`` with ``lstm`` / ``attn`` / ``fc`` keys —
      only ``backbone.*`` tensors are used for this submodule load.
    """
    sd = _strip_outer_wrappers(sd_raw)
    expected = set(backbone.state_dict().keys())

    variants: list[dict[str, Any]] = []

    def add_if_match(cand: dict[str, Any]) -> None:
        if cand and set(cand.keys()) == expected:
            variants.append(cand)

    add_if_match(sd)

    bk_slice = {
        k[len("backbone.") :] : v
        for k, v in sd.items()
        if isinstance(k, str) and k.startswith("backbone.")
    }
    add_if_match(bk_slice)

    if sd and all(isinstance(k, str) and k.startswith("backbone.") for k in sd):
        add_if_match({k[len("backbone.") :] : v for k, v in sd.items()})

    if variants:
        logger.info("Aligned Swin backbone checkpoint keys with timm submodule (%d tensors).", len(variants[0]))
        return variants[0]

    logger.error(
        "BACKBONE_KEY_MISMATCH expected_sample=%s checkpoint_sample=%s backbone_slice_sample=%s",
        sorted(expected)[:50],
        sorted(sd.keys())[:50],
        sorted(bk_slice.keys())[:50],
    )
    raise RuntimeError(
        "Swin backbone checkpoint keys do not match timm submodule state_dict after stripping "
        "`module.` / `model.` / `backbone.` (and after taking only `backbone.*` tensors when present). "
        f"Verify swin_transformer.pt matches `{type(backbone).__name__}` / Swin-T layout.",
    )


def _apply_swin_checkpoint(model: CataractSwinBiLSTM, blob_sw: Any, swin_pt: Path) -> None:
    """Load Swin weights into ``model.backbone`` (timm vs torchvision layout)."""

    if isinstance(blob_sw, nn.Module):
        if _production_loading_strict():
            logger.warning(
                "PRODUCTION_LOADING: %s contains a pickled nn.Module; prefer a pure state_dict export "
                "for auditability (loading via .state_dict()).",
                swin_pt,
            )
        logger.info("Loading pickled backbone module from %s", swin_pt)
        sd_pickled = blob_sw.state_dict()
        if isinstance(model.backbone, TorchVisionSwinEmbedding):
            load_torchvision_swin_into_embedding(model.backbone, sd_pickled)
        else:
            model.backbone.load_state_dict(sd_pickled, strict=True)
        return

    if not isinstance(blob_sw, dict):
        raise TypeError(f"{swin_pt}: expected dict checkpoint or nn.Module, got {type(blob_sw)}")
    try:
        sd_sw = _extract_state_dict(blob_sw)
    except TypeError:
        if blob_sw and all(isinstance(k, str) for k in blob_sw):
            sd_sw = blob_sw
        else:
            sample = sorted(str(k) for k in blob_sw.keys())[:40]
            raise TypeError(
                f"{swin_pt}: cannot extract Swin weights from checkpoint dict (sample_keys={sample!r})",
            ) from None

    if isinstance(model.backbone, TorchVisionSwinEmbedding):
        load_torchvision_swin_into_embedding(model.backbone, sd_sw)
        return

    inner_sw = _backbone_inner_state(model.backbone, sd_sw)
    model.backbone.load_state_dict(inner_sw, strict=True)


def _merge_split_checkpoints(
    model: CataractSwinBiLSTM,
    swin_blob: Any,
    lstm_pt: Path,
    swin_pt: Path,
    sd_l: dict[str, Any],
) -> None:
    """
    Load ``swin_transformer.pt`` into ``model.backbone`` (prefix-normalised),
    then merge head weights from the pre-prepared LSTM state dict.

    ``sd_l`` must already be outer-wrapper stripped and canonicalized (see ``from_paths``).
    """
    if isinstance(lstm_pt, str):
        lstm_pt = Path(lstm_pt)
    if isinstance(sd_l, str):
        raise TypeError("Checkpoint loader received raw string instead of loaded dict/module")
    if not isinstance(sd_l, dict):
        raise TypeError(f"_merge_split_checkpoints: sd_l must be dict, got {type(sd_l).__name__}")
    _sd_sample = sorted(str(k) for k in sd_l.keys() if isinstance(k, str))[:10]
    logger.info(
        "SPLIT_MERGE_PRE lstm_pt_type=%s sd_l_keys_count=%s sd_l_key_sample=%s",
        type(lstm_pt).__name__,
        len(sd_l),
        _sd_sample,
    )

    _apply_swin_checkpoint(model, swin_blob, swin_pt)

    sd_head = {k: v for k, v in sd_l.items() if k.startswith(_HEAD_KEY_PREFIXES)}

    required = _head_param_keys(model)
    req_set = set(required)
    got_set = set(sd_head.keys())

    missing = sorted(req_set - got_set)
    unexpected = sorted(got_set - req_set)

    for uk in unexpected:
        if uk.startswith(_HEAD_KEY_PREFIXES):
            logger.warning(
                "SPLIT_HEAD_UNUSED_CHECKPOINT_KEY lstm_pt=%s key=%s",
                lstm_pt,
                uk,
            )

    if missing:
        logger.error(
            "SPLIT_HEAD_KEY_MISMATCH lstm_pt=%s missing=%s lstm_keys_sample=%s model_head_sample=%s",
            lstm_pt,
            missing[:80],
            sorted(sd_head.keys())[:60],
            sorted(req_set)[:60],
        )
        raise RuntimeError(
            f"transformer_lstm.pt head keys do not match composite model after backbone load: "
            f"missing({len(missing)})={missing[:48]!r}",
        )

    merged = dict(model.state_dict())
    for k in required:
        merged[k] = sd_head[k]

    missing_in_merged = [k for k in required if k not in merged]
    if missing_in_merged:
        logger.error(
            "SPLIT_MERGE_INVARIANT_FAILED lstm_pt=%s missing_required_in_merged=%s",
            lstm_pt,
            missing_in_merged[:64],
        )
        raise RuntimeError(
            f"split merge invariant failed: required head keys absent from merged state_dict: "
            f"{missing_in_merged[:32]!r}",
        )

    model.load_state_dict(merged, strict=True)
    logger.info(
        "Split checkpoints merged successfully: backbone=%s lstm_pt=%s head_param_keys=%d",
        swin_pt,
        lstm_pt,
        len(required),
    )


def checkpoints_directory() -> Path:
    """Same directory as preprocessing.json / class_names.json (``ml_models/checkpoints``)."""

    return Path(__file__).resolve().parent / "checkpoints"


def models_directory() -> Path:
    """
    Weight + config directory.

    Override with ``MODEL_CHECKPOINT_DIR`` or legacy ``MODELS_DIR``.
    Default: ``ml_models/checkpoints``
    """

    raw = os.environ.get("MODEL_CHECKPOINT_DIR", "").strip() or os.environ.get("MODELS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return checkpoints_directory().resolve()


def default_swin_lstm_paths() -> tuple[Path, Path, Path, Path]:
    d = models_directory()
    return (
        d / "swin_transformer.pt",
        d / "transformer_lstm.pt",
        d / "preprocessing.json",
        d / "class_names.json",
    )


def resolve_split_checkpoint_paths(checkpoints_dir: Path) -> tuple[Path, Path] | None:
    pairs: tuple[tuple[str, str], ...] = (
        ("swin_transformer.pt", "transformer_lstm.pt"),
        ("full_swin_model.pt", "full_transformer_lstm_model.pt"),
    )
    for sw_name, lstm_name in pairs:
        sw, lstm = checkpoints_dir / sw_name, checkpoints_dir / lstm_name
        if sw.is_file() and lstm.is_file():
            return sw, lstm
    return None


class SwinBiLSTMCataractBundle:
    """Patch-sequence cataract model + preprocessing config + class names."""

    kind = "swin_bilstm"

    def __init__(
        self,
        model: nn.Module,
        preprocessing_cfg: dict[str, Any],
        class_names: list[str],
        swin_path: Path,
        lstm_path: Path,
        load_notes: str | None = None,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = model.to(self.device)
        self.preprocessing_cfg = preprocessing_cfg
        self.class_names = class_names
        self.swin_path = swin_path.resolve()
        self.lstm_path = lstm_path.resolve()
        self.load_error: str | None = load_notes
        self.train_feat_tensor = None
        self.val_feat_tensor = None

    @property
    def weights_path(self) -> Path:
        return self.lstm_path

    @property
    def train_feats_path(self) -> Path:
        return self.swin_path

    @property
    def val_feats_path(self) -> Path:
        return self.lstm_path

    def forward_logits(self, patches_bt: torch.Tensor) -> tuple[torch.Tensor, str]:
        """patches_bt: (1, T, 3, H, W) with T=12."""

        self.model.train(False)
        self.model.eval()
        patches_bt = patches_bt.to(self.device)
        with torch.inference_mode():
            out = self.model(patches_bt)
        logits = out if isinstance(out, torch.Tensor) else out[0]
        logits = logits.reshape(logits.shape[0], -1)
        return logits.cpu(), "swin_bilstm_attention"

    @classmethod
    def from_combined_checkpoint(
        cls,
        weights_pt: Path,
        preprocessing_json: Path,
        class_names_json: Path,
    ) -> "SwinBiLSTMCataractBundle":
        """Load ``best_model.pt`` — pickled ``nn.Module`` or ``state_dict`` (strict)."""

        pcfg = load_preprocessing_config(preprocessing_json)
        cnames = load_class_names(class_names_json)
        n_cls = len(cnames)

        weights_pt = Path(weights_pt) if isinstance(weights_pt, str) else weights_pt

        try:
            blob = torch.load(weights_pt, map_location=torch.device("cpu"), weights_only=False)
        except TypeError:
            blob = torch.load(weights_pt, map_location=torch.device("cpu"))

        if isinstance(blob, nn.Module):
            blob.train(False)
            if _production_loading_strict():
                logger.warning(
                    "PRODUCTION_LOADING: %s is a pickled full nn.Module; prefer a state_dict checkpoint "
                    "for deployment audit trails.",
                    weights_pt,
                )
            logger.info("Loaded full nn.Module from %s (%s)", weights_pt, type(blob).__name__)
            logger.info("Combined checkpoint bundle ready (pickled module) from %s", weights_pt)
            return cls(blob, pcfg, cnames, weights_pt, weights_pt, None)

        try:
            sd_wrapped = _extract_state_dict(blob)
        except TypeError:
            if not isinstance(blob, dict):
                raise TypeError(
                    f"{weights_pt}: combined checkpoint must be dict, nn.Module, or extractable wrapper; "
                    f"got {type(blob).__name__}",
                ) from None
            stripped = _strip_outer_wrappers(dict(blob))
            try:
                variant = infer_swin_backbone_variant(stripped)
            except TypeError:
                variant = "timm"
                logger.warning(
                    "COMBINED_CKPT_VARIANT_FALLBACK: cannot infer Swin variant from %s; using timm. sample_keys=%s",
                    weights_pt,
                    sorted(stripped.keys())[:30],
                )
            scaffold = CataractSwinBiLSTM(num_classes=n_cls, backbone_variant=variant)
            load_state_dict_from_checkpoint_strict(scaffold, blob, "best_model_state")
        else:
            variant = infer_swin_backbone_variant(sd_wrapped)
            scaffold = CataractSwinBiLSTM(num_classes=n_cls, backbone_variant=variant)
            load_state_dict_from_checkpoint_strict(scaffold, sd_wrapped, "best_model_state")

        scaffold.eval()
        logger.info("Combined checkpoint bundle ready from %s", weights_pt)
        return cls(scaffold, pcfg, cnames, weights_pt, weights_pt, None)

    @classmethod
    def from_paths(
        cls,
        swin_pt: Path,
        lstm_pt: Path,
        preprocessing_json: Path,
        class_names_json: Path,
    ) -> "SwinBiLSTMCataractBundle":
        pcfg = load_preprocessing_config(preprocessing_json)
        cnames = load_class_names(class_names_json)
        n_cls = len(cnames)

        if isinstance(lstm_pt, str):
            lstm_pt = Path(lstm_pt)
        if isinstance(swin_pt, str):
            swin_pt = Path(swin_pt)

        try:
            blob_l = torch.load(lstm_pt, map_location=torch.device("cpu"), weights_only=False)
        except TypeError:
            blob_l = torch.load(lstm_pt, map_location=torch.device("cpu"))

        if isinstance(blob_l, nn.Module):
            raise TypeError(
                f"{lstm_pt}: split checkpoint loading expects a state_dict (dict) in transformer_lstm.pt, "
                "not a pickled nn.Module — use best_model.pt for full-module checkpoints.",
            )

        if isinstance(blob_l, dict) and "model_state_dict" in blob_l:
            blob_l = blob_l["model_state_dict"]

        if isinstance(blob_l, str):
            raise TypeError("Checkpoint loader received raw string instead of loaded dict/module")
        if not isinstance(blob_l, dict):
            raise TypeError(f"lstm checkpoint must be dict, got {type(blob_l)}")

        sd_l = _strip_outer_wrappers(dict(blob_l))
        sd_l, lstm_canon = canonicalize_cataract_checkpoint_keys(sd_l)
        if isinstance(sd_l, str):
            raise TypeError("Checkpoint loader received raw string instead of loaded dict/module")
        if not isinstance(sd_l, dict):
            raise TypeError(f"from_paths: prepared lstm state must be dict, got {type(sd_l).__name__}")
        if lstm_canon:
            logger.info("transformer_lstm.pt canonical_rename (%s keys): sample=%s", len(lstm_canon), lstm_canon[:24])

        for _k in sd_l:
            if isinstance(_k, str) and not _k.startswith(_HEAD_KEY_PREFIXES):
                logger.warning(
                    "SPLIT_LSTM_NON_HEAD_KEY_IGNORED lstm_pt=%s key=%s",
                    lstm_pt,
                    _k,
                )

        blob_sw = _torch_load(swin_pt)
        if isinstance(blob_sw, str):
            if _production_loading_strict():
                logger.error(
                    "PRODUCTION_LOADING: %s contains string path indirection; forbidden when ML_MODELS_PRODUCTION_LOADING is set.",
                    swin_pt,
                )
                raise RuntimeError(
                    f"{swin_pt}: string checkpoint indirection is disabled in production loading mode.",
                )
            logger.warning(
                "SWIN_CHECKPOINT_PATH_INDIRECTION: %s points to another file via string; "
                "loading that path (single-file checkpoints recommended).",
                swin_pt,
            )
            blob_sw = _torch_load(Path(blob_sw))

        if isinstance(blob_sw, nn.Module):
            if _production_loading_strict():
                logger.warning(
                    "PRODUCTION_LOADING: %s is a pickled nn.Module; prefer a state_dict export.",
                    swin_pt,
                )
            blob_sw = blob_sw.state_dict()

        if isinstance(blob_sw, dict) and "model_state_dict" in blob_sw:
            blob_sw = blob_sw["model_state_dict"]

        if isinstance(blob_sw, str):
            raise TypeError("Checkpoint loader received raw string instead of loaded dict/module")
        if not isinstance(blob_sw, dict):
            raise TypeError(f"swin checkpoint must be dict, got {type(blob_sw)}")

        variant = infer_variant_from_swin_blob(blob_sw)
        model = CataractSwinBiLSTM(num_classes=n_cls, backbone_variant=variant)
        _merge_split_checkpoints(model, blob_sw, lstm_pt, swin_pt, sd_l)
        model.eval()
        return cls(model, pcfg, cnames, swin_pt, lstm_pt, None)


def load_swin_bundle_required() -> SwinBiLSTMCataractBundle:
    """
    **Single supported inference entrypoint:** load the Swin–BiLSTM bundle from
    ``MODEL_CHECKPOINT_DIR`` / ``ml_models/checkpoints`` (``best_model.pt`` or split pair).

    Callers (API, diagnostics) should use this instead of ad-hoc ``torch.load`` / model construction.

    Set ``ML_MODELS_PRODUCTION_LOADING=1`` to forbid string path indirection inside Swin checkpoints
    and to emit extra warnings for pickled-module checkpoint formats.
    """
    d = models_directory()
    pre = d / "preprocessing.json"
    cn = d / "class_names.json"
    if not pre.is_file() or not cn.is_file():
        raise RuntimeError(
            f"Swin–BiLSTM requires preprocessing.json and class_names.json under {d}",
        )

    combined = d / "best_model.pt"
    if combined.is_file():
        try:
            return SwinBiLSTMCataractBundle.from_combined_checkpoint(combined, pre, cn)
        except Exception as exc:
            logger.exception("Loading best_model.pt failed; trying split checkpoints.")
            split = resolve_split_checkpoint_paths(d)
            if split is None:
                raise RuntimeError(
                    f"best_model.pt failed ({exc!r}) and no split swin+lstm pair found under {d}",
                ) from exc
            sw, lstm = split
            return SwinBiLSTMCataractBundle.from_paths(sw, lstm, pre, cn)

    split = resolve_split_checkpoint_paths(d)
    if split is not None:
        sw, lstm = split
        return SwinBiLSTMCataractBundle.from_paths(sw, lstm, pre, cn)

    raise RuntimeError(
        f"No Swin–BiLSTM weights in {d}. Provide best_model.pt OR "
        "swin_transformer.pt + transformer_lstm.pt (or full_* pair).",
    )


# Backwards-compatible alias (returns bundle or raises — never None)
def try_load_swin_bundle() -> SwinBiLSTMCataractBundle:
    """Deprecated name — use ``load_swin_bundle_required()``."""
    return load_swin_bundle_required()


__all__ = [
    "SwinBiLSTMCataractBundle",
    "load_swin_bundle_required",
    "try_load_swin_bundle",
    "models_directory",
    "checkpoints_directory",
    "default_swin_lstm_paths",
    "resolve_split_checkpoint_paths",
]
