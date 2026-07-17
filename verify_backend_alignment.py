import os
import sys
from pathlib import Path

import torch
import torchvision
import numpy as np
import cv2

# Ensure backend modules can be imported (project root + backend root for ``ml_models``)
_root = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "backend"))

try:
    from backend.ml_models.swin_bilstm_bundle import load_swin_bundle_required
    from backend.ml_models.retinal_preprocess import extract_patches_grid, patches_to_tensor_batch
    BACKEND_IMPORTS_OK = True
except ImportError as e:
    BACKEND_IMPORTS_OK = False
    IMPORT_ERROR = str(e)


class ForensicsReport:
    def __init__(self):
        self.status = {
            "ENVIRONMENT STATUS": "PASS",
            "DEPENDENCY STATUS": "PASS",
            "CHECKPOINT STATUS": "PASS",
            "PREPROCESSING STATUS": "PASS",
            "PARITY STATUS": "PASS"
        }
        self.mismatches = []
        self.fix_instructions = []

    def log_issue(self, section, issue, fix):
        self.status[section] = "FAIL"
        self.mismatches.append(f"[{section}] {issue}")
        self.fix_instructions.append(fix)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def step1_environment_audit():
    print("\n" + "="*50)
    print("🔍 STEP 1: ENVIRONMENT AUDIT")
    print("="*50)
    
    device = get_device()
    print(f"Python version: {sys.version.split(' ')[0]}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Torchvision version: {torchvision.__version__}")
    print(f"NumPy version: {np.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"MPS Available: {torch.backends.mps.is_available()}")
    print(f"Selected Device: {device}")
    print(f"cuDNN Deterministic: {torch.backends.cudnn.deterministic}")


def step2_dependency_mismatch(report):
    print("\n" + "="*50)
    print("🔧 STEP 2: DEPENDENCY MISMATCH DETECTION")
    print("="*50)

    # Assume notebook used torch 2.x and torchvision 0.15+ based on typical environments
    torch_major = int(torch.__version__.split(".")[0])
    if torch_major < 2:
        report.log_issue(
            "DEPENDENCY STATUS",
            f"PyTorch version {torch.__version__} is too old (expected 2.x).",
            "Install exact version used in training: pip install torch==2.1.0 torchvision==0.16.0"
        )
    
    device = get_device()
    if device.type == "cpu" and (torch.cuda.is_available() or torch.backends.mps.is_available()):
        report.log_issue(
            "DEPENDENCY STATUS",
            "Hardware accelerators available but CPU selected (or fallback occurred).",
            "Force consistent inference device: set device = cuda/mps matching training"
        )
    
    if not torch.backends.cudnn.deterministic and device.type == "cuda":
        report.log_issue(
            "DEPENDENCY STATUS",
            "cuDNN is not set to deterministic.",
            "Enable determinism in backend: torch.backends.cudnn.deterministic = True"
        )
    
    if report.status["DEPENDENCY STATUS"] == "PASS":
        print("✅ No critical dependency mismatches detected.")
    else:
        print("❌ Dependency mismatches found!")


def step3_checkpoint_validation(report):
    print("\n" + "="*50)
    print("📦 STEP 3: STRICT CHECKPOINT VALIDATION")
    print("="*50)

    if not BACKEND_IMPORTS_OK:
        report.log_issue("CHECKPOINT STATUS", f"Could not import backend modules: {IMPORT_ERROR}", "Check PYTHONPATH and ensure backend package is properly structured.")
        print("❌ Skipped due to import errors.")
        return

    ckpt_dir = os.path.join(os.path.dirname(__file__), "backend/ml_models/checkpoints")
    lstm_path = Path(ckpt_dir) / "transformer_lstm.pt"
    swin_path = os.path.join(ckpt_dir, "swin_transformer.pt")

    # 1. Check Swin
    print("Loading swin_transformer.pt (strict=True)...")
    if not os.path.exists(swin_path):
        report.log_issue("CHECKPOINT STATUS", "swin_transformer.pt is missing.", "Ensure checkpoint files are downloaded into backend/ml_models/checkpoints/")
    else:
        try:
            swin_model = torchvision.models.swin_t()
            swin_model.head = torch.nn.Identity()
            ckpt = torch.load(swin_path, map_location="cpu", weights_only=True)
            swin_model.load_state_dict(ckpt["model_state_dict"], strict=True)
            print("✅ Swin Checkpoint loaded successfully (0 missing, 0 unexpected keys)")
        except Exception as e:
            report.log_issue("CHECKPOINT STATUS", f"Swin Checkpoint mismatch: {e}", "Re-export model using strict state_dict export from training notebook")

    # 2. Full bundle (strict split merge or best_model) — head-only lstm.pt alone is not a full state_dict
    print("Loading Swin–BiLSTM bundle (load_swin_bundle_required)...")
    if not lstm_path.is_file():
        report.log_issue("CHECKPOINT STATUS", "transformer_lstm.pt is missing.", "Ensure checkpoint files are downloaded into backend/ml_models/checkpoints/")
    else:
        try:
            load_swin_bundle_required()
            print("✅ Swin–BiLSTM bundle loaded successfully (split or best_model path)")
        except Exception as e:
            report.log_issue(
                "CHECKPOINT STATUS",
                f"Swin–BiLSTM bundle load failed: {e}",
                "Ensure preprocessing.json, class_names.json, and best_model.pt or swin+lstm pair exist under backend/ml_models/checkpoints/",
            )


def step4_preprocessing_parity(report):
    print("\n" + "="*50)
    print("🧪 STEP 4: PREPROCESSING PARITY CHECK")
    print("="*50)

    if not BACKEND_IMPORTS_OK:
        print("❌ Skipped due to import errors.")
        report.log_issue("PREPROCESSING STATUS", "Imports failed.", "Fix backend imports.")
        return

    # Simulate random native image
    dummy_img = np.random.randint(0, 255, (1000, 1000, 3), dtype=np.uint8)
    
    cfg = {
        "patch_rows": 3,
        "patch_cols": 4,
        "image_size": 224,
        "grayscale_to_rgb": False, # image is already 3 channels
        "mean": [0.485, 0.456, 0.406],
        "std":  [0.229, 0.224, 0.225]
    }
    
    try:
        # Backend Processing
        patches, boxes = extract_patches_grid(dummy_img, cfg)
        tensor = patches_to_tensor_batch(patches, cfg)

        print(f"Extracted Patches Shape: {patches.shape} (Expected: 12, 224, 224, 3)")
        print(f"Final Tensor Shape: {tensor.shape} (Expected: 1, 12, 3, 224, 224)")
        print(f"Tensor Mean (Normed): {tensor.mean().item():.4f}, Std: {tensor.std().item():.4f}")

        if patches.shape != (12, 224, 224, 3):
            raise ValueError(f"Invalid patches shape: {patches.shape}")
        if tensor.shape != (1, 12, 3, 224, 224):
            raise ValueError(f"Invalid tensor shape: {tensor.shape}")
            
        print("✅ Preprocessing dimensions match exactly.")
    except Exception as e:
        report.log_issue("PREPROCESSING STATUS", f"Preprocessing failed: {e}", "Ensure patch extraction uses 3x4 grid and no resizing before split")


def step5_single_image_parity(report):
    print("\n" + "="*50)
    print("🧪 STEP 5: SINGLE IMAGE PARITY TEST")
    print("="*50)

    if report.status["CHECKPOINT STATUS"] == "FAIL" or not BACKEND_IMPORTS_OK:
        print("❌ Skipped due to previous critical failures (Checkpoints / Imports).")
        report.log_issue("PARITY STATUS", "Skipped due to upstream failure.", "Fix checkpoint loading first.")
        return

    try:
        device = get_device()

        bundle = load_swin_bundle_required()
        model = bundle.model.to(device)
        model.eval()

        # 2. Notebook simulated logic (Exact mathematical reconstruction of CataractDataset.create_patches)
        dummy_img = np.random.randint(0, 255, (900, 1200, 3), dtype=np.uint8)
        
        # Notebook logic
        nb_patches = []
        h, w, _ = dummy_img.shape
        ph, pw = h // 3, w // 4
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])

        for i in range(3):
            for j in range(4):
                patch = dummy_img[i*ph:(i+1)*ph, j*pw:(j+1)*pw]
                # Skip randomness for parity test
                patch = cv2.resize(patch, (224, 224))
                patch = patch / 255.0
                patch = (patch - mean) / std
                patch = np.transpose(patch, (2,0,1))
                nb_patches.append(patch)
        
        nb_tensor = torch.tensor(np.array(nb_patches), dtype=torch.float32).unsqueeze(0).to(device) # (1, 12, 3, 224, 224)

        # Backend logic
        cfg = {"patch_rows": 3, "patch_cols": 4, "image_size": 224, "grayscale_to_rgb": False, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
        backend_patches, _ = extract_patches_grid(dummy_img, cfg)
        backend_tensor = patches_to_tensor_batch(backend_patches, cfg).to(device)

        tensor_diff = torch.abs(nb_tensor - backend_tensor).max().item()
        print(f"Input Tensor Max Difference: {tensor_diff:.8f}")
        if tensor_diff > 1e-5:
            report.log_issue("PARITY STATUS", f"Input tensors differ significantly (max diff: {tensor_diff})", "Align backend normalizer math exactly with notebook numpy ops.")

        # 3. Inference (full Swin–BiLSTM on patch tensor — matches bundle.model.forward)
        with torch.no_grad():
            nb_logits = model(nb_tensor)
            nb_probs = torch.softmax(nb_logits, dim=1)
            nb_pred = nb_probs.argmax(1).item()
            nb_conf = nb_probs.max().item()

            bk_logits = model(backend_tensor)
            bk_probs = torch.softmax(bk_logits, dim=1)
            bk_pred = bk_probs.argmax(1).item()
            bk_conf = bk_probs.max().item()

        logit_diff = torch.abs(nb_logits - bk_logits).max().item()
        print(f"Logit Max Difference: {logit_diff:.8f}")
        print(f"Notebook Prediction: Class {nb_pred} (Conf: {nb_conf:.4f})")
        print(f"Backend  Prediction: Class {bk_pred} (Conf: {bk_conf:.4f})")

        if logit_diff > 1e-5:
            report.log_issue("PARITY STATUS", f"Logit mismatch detected (diff: {logit_diff:.8f})", "Ensure architecture (dropout, attention scaling) matches notebook mathematical definition exactly.")
        elif nb_pred != bk_pred:
            report.log_issue("PARITY STATUS", "Prediction class mismatch despite close logits.", "Check argmax or float precision limits.")
        else:
            print("✅ Inference Parity Confirmed (< 1e-5 difference).")

    except Exception as e:
        report.log_issue("PARITY STATUS", f"Parity execution failed: {e}", "Debug script/model inference logic.")


def print_final_report(report):
    print("\n" + "="*50)
    print("📊 FINAL REPORT SUMMARY")
    print("="*50)
    
    all_pass = True
    for section, status in report.status.items():
        icon = "✅" if status == "PASS" else "❌"
        print(f"{icon} {section}: {status}")
        if status != "PASS":
            all_pass = False

    print("\n" + "="*50)
    print("🚨 FIX INSTRUCTIONS (MANDATORY SECTION)")
    print("="*50)
    
    if all_pass:
        print("✅ NO FIXES REQUIRED. Pipeline is perfectly aligned.")
    else:
        for idx, (issue, fix) in enumerate(zip(report.mismatches, report.fix_instructions)):
            print(f"\nISSUE {idx+1}: {issue}")
            print(f"👉 FIX: {fix}")

    print("\n" + "="*50)
    match_status = "YES" if all_pass else "NO"
    conf = 100 if all_pass else (list(report.status.values()).count("PASS") / len(report.status)) * 100
    print(f"BACKEND MATCH: {match_status}")
    print(f"CONFIDENCE IN MATCH: {conf:.0f}%")
    print("="*50 + "\n")


if __name__ == "__main__":
    report = ForensicsReport()
    step1_environment_audit()
    step2_dependency_mismatch(report)
    step3_checkpoint_validation(report)
    step4_preprocessing_parity(report)
    step5_single_image_parity(report)
    print_final_report(report)
