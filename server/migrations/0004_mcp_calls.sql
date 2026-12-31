-- Prosode MCP Tool Call Telemetry (matches production D1 schema)

CREATE TABLE IF NOT EXISTS mcp_calls (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  client_name TEXT,
  user_agent TEXT,
  tool_name TEXT NOT NULL,
  outcome TEXT NOT NULL,
  latency_ms INTEGER DEFAULT 0,
  created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_mcp_calls_user_created ON mcp_calls (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_mcp_calls_created ON mcp_calls (created_at DESC);
