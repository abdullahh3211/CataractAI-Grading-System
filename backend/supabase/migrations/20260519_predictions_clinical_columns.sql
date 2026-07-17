-- Applied on hosted project via Supabase MCP (schema drift vs FastAPI insert payload).
-- Idempotent: safe for local `supabase db push` / manual re-run.

ALTER TABLE public.predictions
  ADD COLUMN IF NOT EXISTS predicted_class_id integer,
  ADD COLUMN IF NOT EXISTS predicted_class_name text,
  ADD COLUMN IF NOT EXISTS model_accuracy double precision,
  ADD COLUMN IF NOT EXISTS explanation_text text,
  ADD COLUMN IF NOT EXISTS model_version text,
  ADD COLUMN IF NOT EXISTS full_json_response jsonb,
  ADD COLUMN IF NOT EXISTS confidence_raw double precision,
  ADD COLUMN IF NOT EXISTS confidence_calibrated double precision,
  ADD COLUMN IF NOT EXISTS prediction_entropy double precision,
  ADD COLUMN IF NOT EXISTS reliability_score double precision,
  ADD COLUMN IF NOT EXISTS explanation_summary text;
