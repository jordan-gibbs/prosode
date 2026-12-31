-- Prosode First-Touch Attribution (UTM + Referer) & One-Time Unused Free-Voice Refund Guard
-- Applied strictly to staging D1 (`prosode-db-staging`) first; apply to prod D1 (`prosode-db`) on promote.

ALTER TABLE users ADD COLUMN utm_source TEXT;
ALTER TABLE users ADD COLUMN utm_medium TEXT;
ALTER TABLE users ADD COLUMN utm_campaign TEXT;
ALTER TABLE users ADD COLUMN utm_content TEXT;
ALTER TABLE users ADD COLUMN first_referer TEXT;
ALTER TABLE users ADD COLUMN attribution_json TEXT;
ALTER TABLE users ADD COLUMN free_voice_refunds INTEGER NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS idx_users_utm_source_campaign ON users(utm_source, utm_campaign);
