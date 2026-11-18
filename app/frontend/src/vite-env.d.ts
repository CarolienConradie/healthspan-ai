/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Origin of the API, when it is not served from the same origin. */
  readonly VITE_API_BASE?: string;
  /** "1" in the static build (`--mode static`): read exported JSON, no API. */
  readonly VITE_STATIC_DATA?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
