-- Prosode V2 Cloud Voice Playbook ("Living Agent Writing Skill")
-- Stores structured playbook JSON, agent-ready Markdown skill, last update timestamp,
-- and training recipe version alongside each voice LoRA adapter.

ALTER TABLE voices ADD COLUMN playbook_json TEXT;
ALTER TABLE voices ADD COLUMN playbook_markdown TEXT;
ALTER TABLE voices ADD COLUMN playbook_updated_at TEXT;
ALTER TABLE voices ADD COLUMN recipe_version TEXT;
