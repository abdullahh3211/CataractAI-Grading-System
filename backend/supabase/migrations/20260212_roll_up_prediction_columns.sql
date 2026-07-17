-- One-shot idempotent ALTERs for databases created from an older `schema.sql`
-- (before clinical XAI + observability columns). Safe to run multiple times.

ALTER TABLE public.predictions
  ADD COLUMN IF NOT EXISTS predicted_class_id integer,
  ADD COLUMN IF NOT EXISTS predicted_class_name text,
  ADD COLUMN IF NOT EXISTS model_accuracy double precision,
  ADD COLUMN IF NOT EXISTS explanation_text text,
  ADD COLUMN IF NOT EXISTS model_version text,
  ADD COLUMN IF NOT EXISTS full_json_response jsonb;

COMMENT ON COLUMN public.predictions.predicted_class_id IS '0=Normal, 1=Mild, 2=Moderate, 3=Severe';
COMMENT ON COLUMN public.predictions.model_accuracy IS 'Reported reference accuracy for clinician-facing UI';
COMMENT ON COLUMN public.predictions.full_json_response IS 'Structured clinical API subset for reconstruction / audit';

ALTER TABLE public.predictions
  ADD COLUMN IF NOT EXISTS inference_status text,
  ADD COLUMN IF NOT EXISTS xai_method text,
  ADD COLUMN IF NOT EXISTS heatmap_status text;

COMMENT ON COLUMN public.predictions.inference_status IS 'ok | timeout | ...';
COMMENT ON COLUMN public.predictions.xai_method IS 'e.g. eigen_cam_patch_stitch';
COMMENT ON COLUMN public.predictions.heatmap_status IS 'stored | missing | failed';
