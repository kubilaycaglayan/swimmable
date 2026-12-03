CREATE TABLE IF NOT EXISTS mobile_inference_diagnostics (
 id uuid PRIMARY KEY,
 created_at timestamptz NOT NULL DEFAULT now(),
 user_agent text NOT NULL DEFAULT '',
 payload jsonb NOT NULL DEFAULT '{}',
 artifacts jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS mobile_inference_diagnostics_recent
 ON mobile_inference_diagnostics(created_at DESC);
