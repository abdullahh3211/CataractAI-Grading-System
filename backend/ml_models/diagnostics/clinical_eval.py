"""Offline clinical diagnostics — confusion matrix, severity trends, stability.

Requires a labeled validation tree::

    val_root/
      0/*.jpg   # Normal (canonical index 0)
      1/*.jpg   # Mild Cataract
      2/*.jpg   # Moderate Cataract
      3/*.jpg   # Severe Cataract

Only the locked Swin→BiLSTM→attention→fc stack is exercised (via ``orchestrate_inference``).

Example::

    cd backend && PYTHONPATH=. python -m ml_models.diagnostics.clinical_eval \\
        --checkpoint-dir ml_models/checkpoints \\
        --val-root /path/to/val
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ml_models.clinical_labels import CANONICAL_CLASS_NAMES
from ml_models.pipelines import orchestrate_inference
from ml_models.retinal_preprocess import extract_patches_grid, patches_to_tensor_batch

logger = logging.getLogger(__name__)

_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def discover_val_images(val_root: Path) -> list[tuple[Path, int]]:
    """Return (path, class_index) pairs using numeric subfolders 0..3 only."""

    out: list[tuple[Path, int]] = []
    for cid in range(4):
        sub = val_root / str(cid)
        if not sub.is_dir():
            raise FileNotFoundError(
                f"Missing validation subdirectory {sub} — expected folders 0,1,2,3 under {val_root}",
            )
        for p in sorted(sub.rglob("*")):
            if p.is_file() and p.suffix.lower() in _IMAGE_EXT:
                out.append((p, cid))
    if not out:
        raise RuntimeError(f"No images found under numeric folders in {val_root}")
    return out


def confusion_matrix_np(y_true: list[int], y_pred: list[int], num_classes: int = 4) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=False):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def precision_recall_f1_support(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nc = cm.shape[0]
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / np.maximum(tp + fn, 1e-12)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    support = cm.sum(axis=1).astype(np.int64)
    return precision, recall, f1, support


def _expected_severity(probs_cal: list[float]) -> float:
    return float(sum(i * float(p) for i, p in enumerate(probs_cal)))


def run_random_sample_audit(bundle: Any, samples: list[tuple[Path, int]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path, y_true in samples:
        rgb = _load_rgb(path)
        inf = orchestrate_inference(bundle, rgb)
        probs = inf["diagnostics"]["softmax_probs_calibrated"]
        ent = float(inf["prediction_entropy"])
        rel = float(inf["reliability_score"])
        pred = int(inf["class_index"])
        rows.append(
            {
                "path": str(path),
                "true_class_id": y_true,
                "predicted_class_id": pred,
                "confidence_calibrated": float(inf["confidence"]),
                "entropy_nats": ent,
                "reliability_score": rel,
                "probs_calibrated": probs,
            },
        )
    return rows


def run_patch_determinism(bundle: Any, rgb: np.ndarray) -> bool:
    pcfg = bundle.preprocessing_cfg
    a, boxes_a = extract_patches_grid(rgb, pcfg)
    b, boxes_b = extract_patches_grid(rgb, pcfg)
    if a.shape != b.shape:
        return False
    if not np.array_equal(a, b):
        return False
    if list(boxes_a) != list(boxes_b):
        return False
    ta = patches_to_tensor_batch(a, pcfg)
    tb = patches_to_tensor_batch(b, pcfg)
    return bool(torch.allclose(ta, tb))


def run_stability_same_image(bundle: Any, rgb: np.ndarray, repeats: int = 10) -> dict[str, Any]:
    logits_snap: list[list[float]] = []
    for _ in range(repeats):
        inf = orchestrate_inference(bundle, rgb)
        logits_snap.append(inf["primary_logits"][0])
    ref = np.asarray(logits_snap[0], dtype=np.float64)
    identical = all(np.allclose(ref, np.asarray(row, dtype=np.float64), rtol=1e-6, atol=1e-5) for row in logits_snap[1:])
    return {"logits_runs": logits_snap, "all_identical": identical}


def severity_monotonicity_report(by_true: dict[int, list[float]]) -> dict[str, Any]:
    means_list: list[float] = []
    for c in range(4):
        v = by_true.get(c, [])
        means_list.append(float(np.mean(v)) if v else float("nan"))
    means = {i: means_list[i] for i in range(4)}
    monotone = True
    for i in range(3):
        a, b = means_list[i], means_list[i + 1]
        if np.isnan(a) or np.isnan(b):
            continue
        if a > b + 1e-3:
            monotone = False
            break
    warn = None
    if not monotone:
        warn = (
            "severity collapse detected — mean calibrated expected-severity score is not "
            "non-decreasing across true classes 0→3"
        )
        logger.warning(warn)
    return {"mean_expected_severity_by_true_class": means, "monotone_non_decreasing": monotone, "warning": warn}


def class_collapse_warning(y_pred: list[int]) -> str | None:
    if not y_pred:
        return None
    bc = np.bincount(np.asarray(y_pred, dtype=np.int64), minlength=4)
    dom = int(bc.argmax())
    frac = float(bc[dom] / bc.sum())
    if frac >= 0.85:
        msg = f"CLASS COLLAPSE DETECTED: {frac:.1%} of predictions are class {dom} ({CANONICAL_CLASS_NAMES[dom]})"
        logger.warning(msg)
        return msg
    return None


def run_full_evaluation(val_root: Path, bundle: Any, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    pairs = discover_val_images(val_root)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    y_true: list[int] = []
    y_pred: list[int] = []
    expected_by_true: dict[int, list[float]] = defaultdict(list)

    logger.info("Running full-validation inference on %s images…", len(pairs))
    for path, yt in pairs:
        rgb = _load_rgb(path)
        inf = orchestrate_inference(bundle, rgb)
        probs = inf["diagnostics"]["softmax_probs_calibrated"]
        pred = int(inf["class_index"])
        y_true.append(yt)
        y_pred.append(pred)
        expected_by_true[yt].append(_expected_severity(probs))

    cm = confusion_matrix_np(y_true, y_pred)
    prec, rec, f1, sup = precision_recall_f1_support(cm)

    per_class = []
    for i in range(4):
        per_class.append(
            {
                "class_id": i,
                "class_name": CANONICAL_CLASS_NAMES[i],
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            },
        )

    sample_n = min(20, len(pairs))
    sample_pick = rng.sample(pairs, sample_n)
    random_audit = run_random_sample_audit(bundle, sample_pick)

    mono = severity_monotonicity_report(dict(expected_by_true))
    collapse = class_collapse_warning(y_pred)

    rgb0 = _load_rgb(pairs[0][0])
    patch_ok = run_patch_determinism(bundle, rgb0)
    stab = run_stability_same_image(bundle, rgb0, repeats=10)

    return {
        "validation_images": len(pairs),
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class,
        "severity_monotonicity": mono,
        "class_collapse_warning": collapse,
        "random_sample_audit_n": sample_n,
        "random_sample_audit": random_audit,
        "patch_pipeline_deterministic": patch_ok,
        "stability_same_image": stab,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Clinical Swin–BiLSTM offline evaluation.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Directory with weights + preprocessing.json + class_names.json (sets MODEL_CHECKPOINT_DIR).",
    )
    parser.add_argument("--val-root", type=Path, required=True, help="Labeled val folder with subdirs 0–3.")
    parser.add_argument("--seed", type=int, default=42)
    ns = parser.parse_args(argv)

    ck = ns.checkpoint_dir.expanduser().resolve()
    if not ck.is_dir():
        logger.error("checkpoint-dir is not a directory: %s", ck)
        return 2
    os.environ["MODEL_CHECKPOINT_DIR"] = str(ck)

    from ml_models.swin_bilstm_bundle import load_swin_bundle_required

    try:
        bundle = load_swin_bundle_required()
    except Exception as exc:
        logger.exception("Bundle load failed: %s", exc)
        return 1

    report: dict[str, Any] = {"checkpoint_load": "ok", "checkpoint_dir": str(ck)}
    try:
        report["evaluation"] = run_full_evaluation(ns.val_root.expanduser().resolve(), bundle, ns.seed)
    except Exception as exc:
        logger.exception("Evaluation failed: %s", exc)
        report["checkpoint_load"] = "ok"
        report["evaluation_error"] = repr(exc)
        print(json.dumps(report, indent=2))
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
