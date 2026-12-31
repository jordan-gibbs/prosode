-- Prosode Heavy (35B Thinking) Tier Support
-- Stores per-style model tier ('standard' = 9B pre-RLHF, 'heavy' = 35B-A3B native thinking).

ALTER TABLE voices ADD COLUMN tier TEXT NOT NULL DEFAULT 'standard';
