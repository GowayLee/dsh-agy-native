# Security & Account Compliance Policy

`dsh-agy-native` is engineered around a strict **Zero-ToS-Violation & Local-Only Trust Boundary** model. This document describes the [`GowayLee/dsh-agy-native`](https://github.com/GowayLee/dsh-agy-native) fork; the invariants are inherited from upstream and the data-directory section is the fork's addition.

## 1. Account & Terms-of-Service Safety Invariants

1. **100% Official Binary Egress**:
   - This package contains **zero** OAuth client IDs, **zero** client secrets, and **zero** direct HTTP calls to `cloudcode-pa.googleapis.com` or any Google internal API.
   - All upstream authentication, token refresh, request signing, telemetry envelopes, and streaming calls are performed exclusively by the user's locally installed, Google-signed `agy` executable (`agy acp --stdio`).
2. **100% Untouched Official `systemInstruction` & Circuit Breaker**:
   - Removing Antigravity's default system prompt components (`excludeDefaultComponents: true`) or injecting third-party agent persona headers (`"You are an AI agent powered by..."`) into `request.systemInstruction` triggers Cloud Code Assist edge WAF `429 RESOURCE_EXHAUSTED` / `403 TOS_VIOLATION` flags ([#1597](https://github.com/google-antigravity/antigravity-cli/issues/1597)).
   - `dsh-agy-native` **never** sets `excludeDefaultComponents: true` **and never mutates `_meta.antigravity.systemPrompt`**. Workspace operational guidelines are neutralized and delivered cleanly inside the initial user turn (`contents`).
   - If `agy` encounters an upstream `429 RESOURCE_EXHAUSTED` / `403 PERMISSION_DENIED` response, `dsh-agy-native` trips an **instant attempt-1 circuit breaker** (`session/cancel` + non-retryable `QUOTA` error) so neither `agy` nor DSH hammers Google with multi-attempt retry storms. The adapter also never re-prompts or retries a `session/prompt` on its own.
3. **Ambient API Key Isolation**:
   - `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `AGY_ADC_AUTH`, and `DSH_AGY_LOCAL_KEY` are stripped from the `agy` child environment before spawning so ambient environment variables cannot cause accidental pay-per-token billing or credential cross-contamination.
4. **No Background Binary Replacement**:
   - The adapter pins `AGY_CLI_DISABLE_AUTO_UPDATE=true` for every `agy` process it starts. The CLI's self-updater replaces the running binary under a live ACP host, after which every new session fails; a host whose binary was replaced on disk is retired cleanly (existing sessions drain, new sessions open on a fresh host), so the update stays an explicit user action (`agy update`).

## 2. Local Loopback MCP Bridge Hardening

1. **Loopback-Only Binding**:
   - The Streamable-HTTP MCP bridge binds strictly to `127.0.0.1:0` (never `0.0.0.0`) and is never reachable from external networks.
2. **Per-Session 192-bit Cryptographic Capability Token**:
   - Every ACP session receives a unique `crypto.randomBytes(24).toString('hex')` bearer header (`x-dsh-mcp-token`). Any request without a valid active session token is rejected with `401 Unauthorized`.
3. **Strict Tool Allowlist & Permission Gate**:
   - `agy`'s built-in tools are disabled (`enabledTools: []`).
   - Incoming ACP `session/request_permission` requests are automatically approved **only** when the tool name matches an active DSH tool registered for that exact session; any unrecognized tool request is automatically rejected (`reject_once`).
4. **Argument Sanitization**:
   - Auxiliary fields injected by `agy` (such as undeclared `toolSummary` properties) are stripped before passing arguments back to DeepSeek Harness, preserving strict JSON Schema (`additionalProperties: false`) guarantees.

## 3. Isolated AGY Data Directory

- `agy` runs with `--gemini-dir $DSH_HOME/cache/dsh-agy-native/gemini`. Every trajectory, brain, annotation, log and implicit-state file the plugin causes `agy` to write lands in that plugin-owned directory under the host's DSH home (resolved through the `dshHomePath` service; the package never guesses a `~/.dsh` location).
- The plugin never reads, writes or cleans the user's own `~/.gemini`. Its cleanup code refuses every deletion when the resolved state directory is not the isolated one and says so once in the log.
- Cleanup is bounded to the isolated directory: one-shot sessions (catalog probes, `compaction` / `ephemeral` / title requests, sessions superseded by a cold rebuild) are deleted when they close; the age sweep (`sessionRetentionDays`) removes sessions whose newest `.db*` file expired; the summaries index is dropped only while no session, probe or ACP host is live on the transport.

## 4. Honest Reporting (no hidden processing)

- Every ACP `stopReason`, upstream error banner and usage counter reaches DSH the way `agy` produced it. The adapter never invents `cacheReadTokens`, never estimates usage from time or character counts, and never hides an empty or refused reply behind an implicit re-prompt.

## Reporting Vulnerabilities

Please report security issues via [GitHub Security Advisories](https://github.com/GowayLee/dsh-agy-native/security/advisories/new).
