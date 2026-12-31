-- Prosode Option A: One Writing Style, Two Engines (Standard 9B + Heavy 35B on the same voice slug)
-- Every paid style ($10 flat) trains BOTH Standard (9B) and Heavy (35B Thinking) adapters under one slug.
-- Existing pre-launch users can enable Heavy on their existing styles for $0 (zero downtime).
ALTER TABLE voices ADD COLUMN r2_heavy_adapter_key TEXT;
ALTER TABLE voices ADD COLUMN heavy_status TEXT NOT NULL DEFAULT 'none';
ALTER TABLE voices ADD COLUMN heavy_recipe_version TEXT;
ALTER TABLE voices ADD COLUMN heavy_error_message TEXT;
