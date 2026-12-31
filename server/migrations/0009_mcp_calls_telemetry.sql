-- Persist warming cause, sandbox ID, snapshot, and tier on mcp_calls for cold-start & failover diagnostics

ALTER TABLE mcp_calls ADD COLUMN warming_cause TEXT;
ALTER TABLE mcp_calls ADD COLUMN sandbox_id TEXT;
ALTER TABLE mcp_calls ADD COLUMN snapshot TEXT;
ALTER TABLE mcp_calls ADD COLUMN tier TEXT;

CREATE INDEX IF NOT EXISTS idx_mcp_calls_outcome_created ON mcp_calls (outcome, created_at DESC);
