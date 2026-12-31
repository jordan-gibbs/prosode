# Installing Prosode MCP in Cline (`v0.6.0`)

Prosode is a remote Streamable HTTP MCP server at `https://prosode.dev/v1/mcp` supporting Browser OAuth 2.1 (PKCE) with Dynamic Client Registration. No manual API key or credit card is required (first Standard 9B writing style and `$3` in starter drafting credits are free).

Every `$10` paid writing style trains BOTH **Standard 9B** (`Qwen/Qwen3.5-9B-Base`, `$3/$10` per 1M tokens) and **Prosode Pro 35B Thinking** (`Qwen/Qwen3.5-35B-A3B` FP8, `$6/$20` per 1M tokens) under ONE slug, plus 1 free Gen-2 retrain for both, paired with a **Cloud Style Playbook** (`get_voice_playbook`, `update_voice_playbook`, `GET`/`PATCH /v1/voices/:id/playbook`). Existing pre-launch accounts can unlock Pro on any ready style for `$0` via `enable_pro_voice`.

## Cline MCP Configuration

Add the following entry to your Cline MCP settings file (`cline_mcp_settings.json`):

```json
{
  "mcpServers": {
    "prosode": {
      "type": "streamableHttp",
      "url": "https://prosode.dev/v1/mcp"
    }
  }
}
```

## First-Time Connection
1. Save the configuration and reload MCP servers in Cline.
2. Approve the Browser OAuth 2.1 prompt in your browser (new accounts are created during OAuth with 1 free Standard 9B writing style and `$3` starter credits).
3. Verify the connection by calling `get_account_status` and `list_voices`.
4. Read `https://prosode.dev/SKILL.md` for full onboarding (`train_voice(interview_context, custom_rules)`), Cloud Style Playbook loading (`get_voice_playbook`), framing locks (`tier`, `person`, `audience`, `tense`, `goal`, `register`, `no_anecdotes`, `strict`, `sentence_audit`, `protected_spans`, `banned_strings`, `avoid`), naked choppy 5-12 word `notes`, `return_candidates: 2-4`, and Pre-Delivery Editorial QA via `revise_in_voice` (`$0` edge `atomic`/`delete_sentences` + `reroll_span` with positive `replacement_facts`).

## Headless / API Key Fallback
If your environment cannot open a browser for OAuth, generate a Bearer key (`prs_live_...`) at `https://prosode.dev/app` and add:

```json
{
  "mcpServers": {
    "prosode": {
      "type": "streamableHttp",
      "url": "https://prosode.dev/v1/mcp",
      "headers": {
        "Authorization": "Bearer YOUR_PROSODE_API_KEY"
      }
    }
  }
}
```
