"""Checkpoint dict extraction (model_state_dict wrapper vs flat state_dict)."""

from __future__ import annotations

import unittest

import torch

from ml_models.swin_bilstm_net import (
    TorchVisionSwinEmbedding,
    _extract_state_dict,
    infer_swin_backbone_variant,
    load_torchvision_swin_into_embedding,
)


class TestCheckpointExtract(unittest.TestCase):
    def test_model_state_dict_priority(self) -> None:
        w = torch.zeros(2, 2)
        blob = {"model_state_dict": {"w": w}, "num_classes": 4, "epoch": 1}
        sd = _extract_state_dict(blob)
        self.assertEqual(list(sd.keys()), ["w"])

    def test_model_state_dict_invalid_raises(self) -> None:
        blob = {"model_state_dict": "not_a_dict"}
        with self.assertRaises(TypeError):
            _extract_state_dict(blob)

    def test_model_state_dict_empty_raises(self) -> None:
        blob = {"model_state_dict": {}}
        with self.assertRaises(TypeError):
            _extract_state_dict(blob)

    def test_state_dict_alias(self) -> None:
        w = torch.ones(3)
        blob = {"state_dict": {"l.weight": w}}
        sd = _extract_state_dict(blob)
        self.assertIn("l.weight", sd)

    def test_flat_module_state_dict(self) -> None:
        w = torch.tensor([1.0])
        sd = _extract_state_dict({"head.weight": w})
        self.assertIn("head.weight", sd)

    def test_metadata_only_dict_raises(self) -> None:
        with self.assertRaises(TypeError):
            _extract_state_dict({"epoch": 1, "num_classes": 4})


class TestSwinBackboneVariant(unittest.TestCase):
    def test_infer_torchvision_from_features_keys(self) -> None:
        sd = {"features.1.0.attn.qkv.weight": torch.zeros(1), "features.1.0.attn.proj.bias": torch.zeros(1)}
        self.assertEqual(infer_swin_backbone_variant(sd), "torchvision")

    def test_infer_timm_from_layers_keys(self) -> None:
        sd = {"layers.0.blocks.0.attn.qkv.weight": torch.zeros(1), "patch_embed.proj.weight": torch.zeros(1)}
        self.assertEqual(infer_swin_backbone_variant(sd), "timm")

    def test_load_torchvision_swin_embedding_smoke(self) -> None:
        from torchvision.models import swin_t

        ref = swin_t(weights=None)
        sd = {k: v.clone() for k, v in ref.state_dict().items() if k.startswith(("features.", "norm."))}
        emb = TorchVisionSwinEmbedding()
        load_torchvision_swin_into_embedding(emb, sd)
        x = torch.randn(2, 3, 224, 224)
        y = emb(x)
        self.assertEqual(tuple(y.shape), (2, 768))


if __name__ == "__main__":
    unittest.main()
