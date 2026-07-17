-- Legacy / alternate layout (UUID user_id → auth.users). Prefer `schema.sql` for the FastAPI app:
-- the API stores JWT `sub` as **text** in `user_id` and uses the same RLS pattern as `schema.sql`.
-- For new Supabase projects for this repo, apply `schema.sql` then `migrations/*.sql` if upgrading an older DB.


CREATE TABLE IF NOT EXISTS public.uploads (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users (id) ON DELETE CASCADE,

    storage_path TEXT NOT NULL,
    storage_bucket TEXT NOT NULL,
    content_type TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);



CREATE INDEX IF NOT EXISTS uploads_user_idx ON public.uploads (user_id);




CREATE TABLE IF NOT EXISTS public.predictions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users (id) ON DELETE CASCADE,
    upload_id UUID REFERENCES public.uploads (id) ON DELETE SET NULL,
    label TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,

    class_index INTEGER,
    gradcam_notes TEXT,

    train_feature_stats JSONB,
    val_feature_stats JSONB,

    logits JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


CREATE INDEX IF NOT EXISTS predictions_user_idx ON public.predictions (user_id);




CREATE INDEX IF NOT EXISTS predictions_upload_idx ON public.predictions (upload_id);




CREATE TABLE IF NOT EXISTS public.heatmaps (


    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),




    prediction_id UUID REFERENCES public.predictions (id) ON DELETE CASCADE,


    user_id UUID NOT NULL REFERENCES auth.users (id) ON DELETE CASCADE,


    bucket TEXT,



    storage_path TEXT,





    base64_digest JSONB,




    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()


);




CREATE INDEX IF NOT EXISTS heatmaps_prediction_idx ON public.heatmaps (prediction_id);




CREATE TABLE IF NOT EXISTS public.model_logs (


    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),




    prediction_id UUID REFERENCES public.predictions (id) ON DELETE CASCADE,


    user_id UUID NOT NULL REFERENCES auth.users (id) ON DELETE CASCADE,


    level TEXT NOT NULL DEFAULT 'info',




    message TEXT NOT NULL,



    metadata JSONB,






    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()


);




CREATE INDEX IF NOT EXISTS model_logs_prediction_idx ON public.model_logs (prediction_id);


CREATE INDEX IF NOT EXISTS model_logs_user_idx ON public.model_logs (user_id);
