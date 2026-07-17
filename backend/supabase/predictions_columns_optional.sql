-- Optional: extra columns for inference observability (run in Supabase SQL editor if desired).
-- Backend already stores core fields in `predictions`; service-role inserts bypass RLS.

ALTER TABLE public.predictions
  ADD COLUMN IF NOT EXISTS inference_status text,
  ADD COLUMN IF NOT EXISTS xai_method text,
  ADD COLUMN IF NOT EXISTS heatmap_status text;

COMMENT ON COLUMN public.predictions.inference_status IS 'ok | fallback | timeout | xai_failed, etc.';
COMMENT ON COLUMN public.predictions.xai_method IS 'e.g. eigen_cam_patch_stitch';
COMMENT ON COLUMN public.predictions.heatmap_status IS 'stored | skipped | failed';
