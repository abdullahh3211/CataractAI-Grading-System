"""Checkpoint canonical naming (attention→attn, layer_norm→norm, head/classifier→fc, lstm)."""

from __future__ import annotations

import unittest

import torch

from ml_models.swin_bilstm_net import canonicalize_cataract_checkpoint_keys


class TestCheckpointCanonicalize(unittest.TestCase):
    def test_attention_and_head_aliases(self) -> None:
        sd = {
            "attention.0.weight": torch.zeros(2, 2),
            "attention.2.bias": torch.zeros(1),
            "head.weight": torch.zeros(4, 4),
            "head.bias": torch.zeros(4),
        }
        out, log = canonicalize_cataract_checkpoint_keys(sd)
        self.assertIn("attn.0.weight", out)
        self.assertIn("attn.2.bias", out)
        self.assertIn("fc.weight", out)
        self.assertIn("fc.bias", out)
        self.assertGreaterEqual(len(log), 4)

    def test_layer_norm_classifier_and_lstm(self) -> None:
        sd = {
            "layer_norm.weight": torch.ones(2),
            "layer_norm.bias": torch.zeros(2),
            "classifier.weight": torch.zeros(3, 2),
            "classifier.bias": torch.zeros(3),
            "lstm.weight_ih_l0": torch.zeros(4, 4),
        }
        out, log = canonicalize_cataract_checkpoint_keys(sd)
        self.assertIn("norm.weight", out)
        self.assertIn("norm.bias", out)
        self.assertIn("fc.weight", out)
        self.assertIn("fc.bias", out)
        self.assertIn("lstm.weight_ih_l0", out)
        self.assertGreaterEqual(len(log), 4)

    def test_collision_raises(self) -> None:
        sd = {"attention.0.weight": torch.zeros(2), "attn.0.weight": torch.ones(2)}
        with self.assertRaises(RuntimeError):
            canonicalize_cataract_checkpoint_keys(sd)


if __name__ == "__main__":
    unittest.main()
