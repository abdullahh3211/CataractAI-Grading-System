-- Clinical calibration + uncertainty columns (service-role inserts).

ALTER TABLE public.predictions
  ADD COLUMN IF NOT EXISTS confidence_raw double precision,
  ADD COLUMN IF NOT EXISTS confidence_calibrated double precision,
  ADD COLUMN IF NOT EXISTS prediction_entropy double precision,
  ADD COLUMN IF NOT EXISTS reliability_score double precision,
  ADD COLUMN IF NOT EXISTS explanation_summary text;

COMMENT ON COLUMN public.predictions.confidence_raw IS 'Max-class probability from unscaled logits (pre-temperature)';
COMMENT ON COLUMN public.predictions.confidence_calibrated IS 'Max-class probability after temperature-scaled softmax';
COMMENT ON COLUMN public.predictions.prediction_entropy IS 'Entropy (nats) of calibrated class distribution';
