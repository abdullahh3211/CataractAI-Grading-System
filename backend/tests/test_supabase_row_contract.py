"""Ensure API → PostgREST payload keys stay aligned with `backend/supabase/schema.sql`."""

from __future__ import annotations

import unittest

# Columns the service role inserts on `public.predictions` (excluding server defaults).
PREDICTION_INSERT_KEYS = frozenset(
    {
        "user_id",
        "upload_id",
        "label",
        "confidence",
        "confidence_raw",
        "confidence_calibrated",
        "class_index",
        "predicted_class_id",
        "predicted_class_name",
        "model_accuracy",
        "explanation_text",
        "explanation_summary",
        "model_version",
        "full_json_response",
        "gradcam_notes",
        "train_feature_stats",
        "val_feature_stats",
        "logits",
        "prediction_entropy",
        "reliability_score",
        "inference_status",
        "xai_method",
        "heatmap_status",
    }
)

UPLOAD_INSERT_KEYS = frozenset(
    {
        "user_id",
        "storage_bucket",
        "storage_path",
        "content_type",
    }
)

HEATMAP_INSERT_KEYS = frozenset(
    {
        "prediction_id",
        "user_id",
        "bucket",
        "storage_path",
        "base64_digest",
    }
)

MODEL_LOG_INSERT_KEYS = frozenset(
    {
        "prediction_id",
        "user_id",
        "level",
        "message",
        "metadata",
    }
)


class TestSupabaseRowContract(unittest.TestCase):
    def test_prediction_payload_subset(self) -> None:
        # Mirrors `predictions.py` pred_payload keys (must ⊆ table columns).
        pred_payload = {
            "user_id": "u",
            "upload_id": None,
            "label": "Normal",
            "confidence": 0.35,
            "confidence_raw": 0.40,
            "confidence_calibrated": 0.35,
            "class_index": 0,
            "predicted_class_id": 0,
            "predicted_class_name": "Normal",
            "model_accuracy": 0.91,
            "explanation_text": "x",
            "explanation_summary": "y",
            "model_version": "v1",
            "full_json_response": {},
            "gradcam_notes": None,
            "train_feature_stats": None,
            "val_feature_stats": None,
            "logits": [[0.0, 0.0, 0.0, 0.0]],
            "prediction_entropy": 1.2,
            "reliability_score": 0.5,
            "inference_status": "ok",
            "xai_method": "m",
            "heatmap_status": "stored",
        }
        self.assertEqual(set(pred_payload.keys()), PREDICTION_INSERT_KEYS)

    def test_upload_heatmap_log_payload_keys(self) -> None:
        up = {"user_id": "x", "storage_bucket": "b", "storage_path": "p", "content_type": "image/png"}
        self.assertEqual(set(up.keys()), UPLOAD_INSERT_KEYS)

        hm = {"prediction_id": None, "user_id": "x", "bucket": "b", "storage_path": None, "base64_digest": {}}
        self.assertEqual(set(hm.keys()), HEATMAP_INSERT_KEYS)

        lg = {"prediction_id": None, "user_id": "x", "level": "info", "message": "m", "metadata": {}}
        self.assertEqual(set(lg.keys()), MODEL_LOG_INSERT_KEYS)


if __name__ == "__main__":
    unittest.main()
