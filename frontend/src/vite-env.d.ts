/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_SUPABASE_URL: string
  readonly VITE_SUPABASE_ANON_KEY: string
  /** Preferred: FastAPI origin, e.g. http://127.0.0.1:8000 */
  readonly VITE_API_BASE_URL?: string
  /** @deprecated Use VITE_API_BASE_URL — kept for older .env files */
  readonly VITE_API_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
