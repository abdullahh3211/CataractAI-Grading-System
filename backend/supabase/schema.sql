-- Apply in Supabase Dashboard → SQL (new project).
-- Backend uses the service role for inserts (bypasses RLS). Policies below scope access for authenticated JWT users on PostgREST/Storage.

BEGIN;

CREATE TABLE IF NOT EXISTS public.uploads (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid (),
  user_id text NOT NULL,
  storage_bucket text NOT NULL,
  storage_path text NOT NULL,
  content_type text,
  created_at timestamptz NOT NULL DEFAULT now()
);

-- Prediction row must match `fastapi_service.app.routers.predictions` insert payload (+ slim retry).
CREATE TABLE IF NOT EXISTS public.predictions (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid (),
  user_id text NOT NULL,
  upload_id uuid REFERENCES public.uploads (id) ON DELETE SET NULL,
  label text NOT NULL,
  confidence double precision NOT NULL,
  class_index integer,
  gradcam_notes text,
  train_feature_stats jsonb,
  val_feature_stats jsonb,
  logits jsonb,
  predicted_class_id integer,
  predicted_class_name text,
  model_accuracy double precision,
  explanation_text text,
  model_version text,
  full_json_response jsonb,
  inference_status text,
  xai_method text,
  heatmap_status text,
  confidence_raw double precision,
  confidence_calibrated double precision,
  prediction_entropy double precision,
  reliability_score double precision,
  explanation_summary text,
  created_at timestamptz NOT NULL DEFAULT now ()
);

CREATE TABLE IF NOT EXISTS public.heatmaps (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid (),
  prediction_id uuid REFERENCES public.predictions (id) ON DELETE CASCADE,
  user_id text NOT NULL,
  bucket text NOT NULL,
  storage_path text,
  base64_digest jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.model_logs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid (),
  prediction_id uuid REFERENCES public.predictions (id) ON DELETE SET NULL,
  user_id text NOT NULL,
  level text NOT NULL,
  message text NOT NULL,
  metadata jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_uploads_user_id ON public.uploads (user_id);
CREATE INDEX IF NOT EXISTS idx_predictions_user_id ON public.predictions (user_id);
CREATE INDEX IF NOT EXISTS idx_heatmaps_user_id ON public.heatmaps (user_id);
CREATE INDEX IF NOT EXISTS idx_heatmaps_prediction_id ON public.heatmaps (prediction_id);
CREATE INDEX IF NOT EXISTS idx_model_logs_user_id ON public.model_logs (user_id);

ALTER TABLE public.uploads ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.predictions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.heatmaps ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.model_logs ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS uploads_select_own ON public.uploads;
DROP POLICY IF EXISTS uploads_insert_own ON public.uploads;
DROP POLICY IF EXISTS predictions_select_own ON public.predictions;
DROP POLICY IF EXISTS predictions_insert_own ON public.predictions;
DROP POLICY IF EXISTS heatmaps_select_own ON public.heatmaps;
DROP POLICY IF EXISTS heatmaps_insert_own ON public.heatmaps;
DROP POLICY IF EXISTS model_logs_select_own ON public.model_logs;
DROP POLICY IF EXISTS model_logs_insert_own ON public.model_logs;

CREATE POLICY uploads_select_own ON public.uploads
  FOR SELECT TO authenticated USING (user_id = (SELECT auth.uid()::text));

CREATE POLICY uploads_insert_own ON public.uploads
  FOR INSERT TO authenticated WITH CHECK (user_id = (SELECT auth.uid()::text));

CREATE POLICY predictions_select_own ON public.predictions
  FOR SELECT TO authenticated USING (user_id = (SELECT auth.uid()::text));

CREATE POLICY predictions_insert_own ON public.predictions
  FOR INSERT TO authenticated WITH CHECK (user_id = (SELECT auth.uid()::text));

CREATE POLICY heatmaps_select_own ON public.heatmaps
  FOR SELECT TO authenticated USING (user_id = (SELECT auth.uid()::text));

CREATE POLICY heatmaps_insert_own ON public.heatmaps
  FOR INSERT TO authenticated WITH CHECK (user_id = (SELECT auth.uid()::text));

CREATE POLICY model_logs_select_own ON public.model_logs
  FOR SELECT TO authenticated USING (user_id = (SELECT auth.uid()::text));

CREATE POLICY model_logs_insert_own ON public.model_logs
  FOR INSERT TO authenticated WITH CHECK (user_id = (SELECT auth.uid()::text));

INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES ('clinical-uploads', 'clinical-uploads', FALSE, NULL, NULL),
       ('clinical-heatmaps', 'clinical-heatmaps', FALSE, NULL, NULL)
ON CONFLICT (id) DO NOTHING;

DROP POLICY IF EXISTS storage_clinical_uploads_insert ON storage.objects;
DROP POLICY IF EXISTS storage_clinical_uploads_select ON storage.objects;
DROP POLICY IF EXISTS storage_clinical_heatmaps_insert ON storage.objects;
DROP POLICY IF EXISTS storage_clinical_heatmaps_select ON storage.objects;

CREATE POLICY storage_clinical_uploads_insert ON storage.objects
  FOR INSERT TO authenticated WITH CHECK (
    bucket_id = 'clinical-uploads'
    AND (storage.foldername (name))[1] = auth.uid()::text
  );

CREATE POLICY storage_clinical_uploads_select ON storage.objects
  FOR SELECT TO authenticated USING (
    bucket_id = 'clinical-uploads'
    AND (storage.foldername (name))[1] = auth.uid()::text
  );

CREATE POLICY storage_clinical_heatmaps_insert ON storage.objects
  FOR INSERT TO authenticated WITH CHECK (
    bucket_id = 'clinical-heatmaps'
    AND (storage.foldername (name))[1] = auth.uid()::text
  );

CREATE POLICY storage_clinical_heatmaps_select ON storage.objects
  FOR SELECT TO authenticated USING (
    bucket_id = 'clinical-heatmaps'
    AND (storage.foldername (name))[1] = auth.uid()::text
  );

COMMIT;
