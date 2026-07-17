# `ml_models/checkpoints` — FYP weights & config

Put your trained artifacts **here** (this is the default directory; override with env `MODEL_CHECKPOINT_DIR`).

| File | Purpose |
|------|--------|
| `preprocessing.json` | Patch grid, image size, mean/std (required) |
| `class_names.json` | Class index → label (required) |
| **`best_model.pt`** | **Preferred:** full pickled `nn.Module` or `state_dict` for Swin + BiLSTM (same forward as training) |
| `swin_transformer.pt` + `transformer_lstm.pt` | Split checkpoints (backbone + head/LSTM scaffold); backbone may be **timm** (`layers.*`) or **torchvision** `swin_t` (`features.*`) — detected automatically |
| `full_swin_model.pt` + `full_transformer_lstm_model.pt` | Same split layout under alternate names used by some training exports |

There is **no** alternate inference path: if these artifacts and `preprocessing.json` do not load a valid **Swin–BiLSTM** bundle, the API **refuses to start** (fail-fast).

`pipeline_config.json` and `training_metadata.json` are metadata only.
