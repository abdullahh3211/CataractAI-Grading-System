# Optional `backend/models`

**The FYP integration uses `ml_models/checkpoints/` by default.**  
Copy or symlink weights there, or set:

- `MODEL_CHECKPOINT_DIR` — absolute path to a folder containing `preprocessing.json`, `class_names.json`, and `best_model.pt` (or split Swin/LSTM `.pt` files).

This directory is only used if `MODEL_CHECKPOINT_DIR` / `MODELS_DIR` points here.
