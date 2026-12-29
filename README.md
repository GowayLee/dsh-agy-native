# dsh-agy-native

[简体中文](./README.zh-CN.md) | [Security & ToS policy](./SECURITY.md)

**ToS-safe native DeepSeek Harness (`dsh`) LLM provider for Google AI Pro / Ultra subscriptions, served by the official Antigravity CLI (`agy acp --stdio`).**

This is the [`GowayLee/dsh-agy-native`](https://github.com/GowayLee/dsh-agy-native) fork of [`weijiafu14/dsh-agy-native`](https://github.com/weijiafu14/dsh-agy-native) (MIT, upstream author retained). The README describes the fork: a native-style provider surface (model whitelist, per-model context window, default reasoning level), a plugin-owned isolated AGY data directory with a file-system cleanup loop, honest terminal outcomes, and usage reporting built only on what `agy` actually measures.

![How DSH and AGY collaborate in one turn](https://raw.githubusercontent.com/weijiafu14/dsh-agy-native/main/docs/how-one-turn-works.png)

## What the adapter is responsible for

`dsh-agy-native` registers one `LlmAdapter` route in DSH and keeps every upstream request inside the user's own Google-signed `agy` binary over the Agent Client Protocol. The adapter owns four things:

- **Catalog and routing.** It discovers the models the subscription offers, groups them into families with reasoning levels, and maps each DSH `(model, reasoningEffort)` to the exact raw `agy` model ID through one `session/set_model` call.
- **Sessions and history.** It keeps one ACP session per conversation, resumes it after a restart (`session/resume`, falling back to `session/load`), or rebuilds it from the DSH message history into `agy`'s SQLite trajectory.
- **Tool execution hand-off.** It exposes the DSH tools of the session as native `agy` tools over a loopback MCP bridge, yields every tool call to DSH, and feeds the results back. DSH executes all tools under its own approval policy; `agy`'s built-in tools stay disabled.
- **Honest reporting.** Every ACP `stopReason`, stream interruption, upstream `429`/`403` banner and usage counter reaches DSH the way `agy` produced it.

Everything beyond that boundary is out of scope for this adapter: there is no OAuth scraping, no direct `cloudcode-pa` HTTP, no in-place repair of `agy` trajectories, no native audio handling, no implicit re-prompt of an empty reply, no doctor CLI and no configurable worker pool size.

## Prerequisites

1. Node.js `>= 22.13.0`, DeepSeek Harness `0.4.0-alpha.1` or newer (`@deepseek-ai/dsh-llm`, `@deepseek-ai/dsh-attachment`).
2. The official Antigravity CLI (`agy`, for example `~/.local/bin/agy`), signed in with `agy login`. The adapter pins `AGY_CLI_DISABLE_AUTO_UPDATE=true` for the processes it starts, because the CLI's background self-update replaces the running binary under a live ACP host and makes every new session fail; run `agy update` yourself and the running host is retired on the next request.

## Installation

Build the fork and add it to a profile as a local package:

```bash
git clone https://github.com/GowayLee/dsh-agy-native.git
cd dsh-agy-native
npm ci
npm test
npm pack
dsh plugin --profile web add -w ./dsh-agy-native-<version>.tgz
```

The bundle's own `cordis.patch.yml` registers the provider row `agy-acp`. The npm release line `dsh-agy-native` is upstream's; the fork's changes arrive here first.

Once enabled, pick **Antigravity (Google AI Ultra / Pro)** in the DSH model picker and choose a model family and reasoning level.

## Configuration

Every field is a live setting in **DSH Settings → Plugins** (volatile fields are read on each request, so edits apply without a restart) and can also be written in a profile's `cordis.patch.yml`. A patch row that targets the bundle's row `agy-acp` replaces its `config` wholesale.

```yaml
# ~/.dsh/profiles/web/cordis.patch.yml
- id: agy-acp
  config:
    # Expose these families, in this order. Empty (or absent) exposes everything agy advertises.
    models:
      - id: gemini-4-neon
        reasoning: xhigh        # default level for this family
      - id: gemini-4-helium
        contextWindow: 200000   # absolute window, bypasses maxContextWindow
      - id: gemini-4-carbon
    reasoning: high             # route-level default for families whose row sets none
    maxContextWindow: 500000    # cap for families without their own contextWindow (0 = uncapped)
    sessionRetentionDays: 7     # age sweep of the plugin-owned data directory (0 = off)
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `providerId` | `"agy-acp"` | Provider route registered in `ctx.llm`. |
| `providerName` | `"Antigravity (AGY ACP)"` | Display name in selectors; enriched with the subscription tier (`Antigravity (Google AI Ultra)`). |
| `agyPath` | `""` | Explicit path to `agy`. When empty the adapter resolves `AGY_BIN`, `~/.local/bin/agy`, then `PATH`. |
| `workingDirectory` | `""` | Working directory passed to `agy acp`. When empty, the fixed empty directory `$DSH_HOME/cache/dsh-agy-native/workspace`: `agy` writes the cwd into its system prompt, so a stable path keeps `session/resume` on the prefix cache after a restart or idle reclaim. |
| `idleMinutes` | `60` | Minutes of inactivity before an ACP session is closed (`0` keeps it warm). |
| `batchWindowMs` | `25` | Window that coalesces concurrent MCP tool calls into one DSH parallel batch. |
| `startupTimeoutMs` | `30000` | Timeout for the `agy acp` handshake and `session/new`. |
| `requestTimeoutMs` | `0` | Per-turn prompt timeout; `0` defers to DSH cancellation. |
| `maxToolOutputBytes` | `0` | UTF-8 safe byte cap per tool output over the bridge; `0` leaves sizing to DSH. |
| `maxContextWindow` | `500000` | Window advertised to DSH for every family without an absolute `contextWindow` in `models`; `0` advertises the raw window. |
| `reasoning` | – | Route-level default reasoning level (`low`, `medium`, `high`, `xhigh`). |
| `models` | `[]` | Rows `{ id, contextWindow?, reasoning? }`. `id` is the family ID the catalog advertises (`gemini-4-neon`). |
| `resumeSessions` | `true` | Re-attach a closed ACP session (`session/resume`, else `session/load`) before rebuilding it from history. |
| `sessionRetentionDays` | `7` | Days to keep trajectory files inside the plugin-owned data directory; `0` disables the sweep. |

### How the catalog is exposed

- **Whitelist and order.** A non-empty `models` list is both the set of families DSH may pick and their order in the picker. Routing never consults the whitelist: `resolveModel()` and `stream()` keep serving any model an existing session already uses, with its full reasoning metadata. DSH's own picker checks the exposed list when a model is selected for a session, so a family removed from `models` stays usable where it is already selected and becomes unselectable for new selections.
- **Windows.** A row's `contextWindow` is advertised as is, above or below `maxContextWindow`. Every other family advertises `min(raw window, maxContextWindow)`, where the raw window is the size `agy` reports in `usage_update.size` (recorded for the family even when the report comes from a non-default reasoning variant such as `gemini-4-neon-xhigh`) or the model family default before the first report.
- **Default reasoning level.** A family's default is its row's `reasoning`, else the route-level `reasoning`, else the family's own default. A configured level applies only when the family offers it, so `dsh-llm` never sees a default outside the family's levels; the log names the ignored level.
- **Pinned families.** When a family named in `models` is missing from one `agy` catalog probe, it stays exposed from the previous catalog (restored from the disk cache at start) and the log says so. A flapping probe never turns the provider's settings page red; `agy` itself decides on `session/set_model` whether the model is still served.
- **Change announcements.** Whenever the exposed catalog changes (ids, order, windows, default levels, tier) because of a probe or a settings edit, the adapter emits `llm/models-updated` and open model selectors reload.

## Isolated data directory and cleanup

`agy` runs with `--gemini-dir $DSH_HOME/cache/dsh-agy-native/gemini`, so every file the plugin causes `agy` to write lands in a plugin-owned directory: trajectories (`conversations/<id>.db*`, `brain/<id>/`, `annotations/<id>.*`), logs (`log/acp-*.log`) and implicit state. The plugin itself never reads, writes or cleans the user's own `~/.gemini`, and it refuses every deletion when the state directory is not the isolated one.

Files leave the directory through three paths:

- **One-shot sessions** (catalog probes, `compaction`, `ephemeral` and title requests, and sessions superseded by a cold rebuild) are deleted as soon as they close.
- **Age sweep.** Once per hour at most, sessions whose newest `.db*` file is older than `sessionRetentionDays` are removed together with their brain and annotation files. A session is judged by its newest database file because SQLite in WAL mode touches `-wal` while `.db` stays old.
- **Summaries index.** `conversation_summaries.db` is dropped after a cleanup that removed sessions, or when it grew past what the remaining sessions justify, and only while no session, probe or ACP host is live on the transport.

## Sessions

A conversation owns one ACP session. While it is warm, each DSH step sends only the new messages (tool results, new user turn) and `agy` keeps the context. After a restart the adapter resumes the session (`session/resume`, or `session/load` on hosts without resume); when the history prefix changed (compaction, fork, a model switch from another provider) it rebuilds the trajectory from the DSH messages into `agy`'s SQLite database and loads that session. Historical images are replayed as text; new images are forwarded as image blocks.

The adapter records which history step each ACP session last synced in `$DSH_HOME/state/dsh-agy-native/session-digests.json`. When a conversation was rewound in place (DSH continues from an earlier message) after its session went idle or DSH restarted, the trajectory still holds the discarded turns, so the adapter rebuilds instead of resuming. Entries leave the index with their session files.

A host whose binary was replaced on disk keeps serving its existing sessions and is retired once they drain; new sessions open on a fresh host.

## Terminal outcomes and usage

Every `stopReason` is reported as it happened: a cancelled turn is `aborted`, `refusal` is `CONTENT_REFUSED`, an empty or whitespace-only reply is `EMPTY_RESPONSE` (DSH's retry policy decides what follows), anything else is `INVALID_RESPONSE`. An upstream `429`/`403` banner in the stream cancels the turn at once as a non-retryable error. When the host process exits mid-turn, the adapter first lets stdout drain so the last frame `agy` managed to write reaches its request, then rejects whatever is still pending with the generic exit error (2 seconds at most). The adapter never re-prompts `agy` to hide an outcome and never retries a `session/prompt`.

Usage reporting follows the cadence `agy 1.6.4` was measured to produce (one- and multi-step tool turns, 2026-12): after every model call of a `session/prompt`, `agy` sends a `usage_update` whose `_meta.antigravity.turnUsage` is the running total over the whole prompt, and the final `PromptResponse.usage` equals the last total. The adapter therefore reports, for each such frame, the exact difference to the previous total. The chunks of one prompt sum to `PromptResponse.usage`, and the last chunk is the final model call's own context level, which is what `dsh-token-meter` anchors on. A frame without `turnUsage` (the window announcement at the start of a prompt) reports nothing, and a prompt whose frames carried no totals reports `PromptResponse.usage` once when it ends. Nothing is estimated: no time-based cache assumption, no character-count heuristic, no invented `cacheReadTokens`.

On the wire, `inputTokens` excludes `cachedReadTokens`, `outputTokens` already contains `thoughtTokens`, and the reported total is `input + cachedRead + cachedWrite + output`. Each DSH step is its own `stream()` that ends with `finish(tool-calls)` and lands its own assistant message, and `agy`'s authoritative frame for a step arrives before that step's tool calls go out, so the usage of step *k* lands in stream *k*. `dsh-token-ledger` therefore records every step as its own entry and a turn's records sum exactly to `PromptResponse.usage`, while `dsh-token-meter` anchors on the final step's real single-step level.

`clientInfo.version` (ACP `initialize`) and the MCP bridge's `serverInfo.version` both report this package's version.

## Tool routing

The adapter uses ACP's `--process-per-session` when the installed CLI supports it, so each new ACP session discovers its own MCP catalog while conversation turns keep a warm session ([ACP flag reference](https://antigravity.google/docs/ide/extensions/acp/#flags)). The model sees the session's active eager DSH tools as `mcp_dsh_<tool>`; when the active tool set changes mid-session the next turn rebuilds the session so `tools/list` reflects it. Permission to enter the bridge is granted only for a tool registered on that session's bridge. `agy`-injected argument fields such as `toolSummary` are stripped before the call reaches DSH.

## Testing

```bash
npm test         # offline: unit, fake-agy adapter, storage, real Cordis + LlmRuntime integration
npm run test:live # opt-in end-to-end against your signed-in `agy` (spends quota)
```

The offline suites spawn a fake `agy` (`test/fixtures/fake-agy.mjs`) in a temporary state directory and pin `AGY_BIN` to it, so no test can reach the real binary or `~/.gemini`.

## License

[MIT](./LICENSE) © weijiafu14; fork changes © GowayLee.
