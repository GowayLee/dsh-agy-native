import type { Volatile } from '@deepseek-ai/cordis';
import z from '@deepseek-ai/schemastery';
import { REASONING_LEVELS, type AgyModelRule, type AgyReasoningLevel, type ResolvedAgyAcpConfig } from './types.js';

export const DEFAULT_PROVIDER_ID = 'agy-acp';
export const DEFAULT_PROVIDER_NAME = 'Antigravity (AGY ACP)';
/**
 * Cap advertised DSH `contextWindow` at 500k by default so DSH's visible compaction
 * (`thresholdRatio = 0.8` -> 400k) preempts `agy`'s silent ~500k internal `CHECKPOINT` freeze.
 */
export const DEFAULT_MAX_CONTEXT_WINDOW = 500_000;

const ReasoningLevel = z.union(REASONING_LEVELS);

export const Config = z.object({
  providerId: z
    .string()
    .default(DEFAULT_PROVIDER_ID)
    .description('Provider route ID registered in DeepSeek Harness (e.g. agy-acp).'),
  providerName: z
    .string()
    .default(DEFAULT_PROVIDER_NAME)
    .volatile()
    .description('Display name shown in DSH model selectors and settings.'),
  agyPath: z
    .string()
    .default('')
    .volatile()
    .description('Optional explicit path to the official `agy` binary. Leave empty for auto-discovery (~/.local/bin/agy or PATH).'),
  workingDirectory: z
    .string()
    .default('')
    .volatile()
    .description('Optional working directory passed to `agy acp` (leave empty to use the plugin-owned empty directory under the DSH cache).'),
  idleMinutes: z
    .natural()
    .min(0)
    .max(1440)
    .default(60)
    .volatile()
    .description('Minutes of inactivity before an idle ACP session is closed (0 = keep warm indefinitely).'),
  batchWindowMs: z
    .natural()
    .min(0)
    .max(500)
    .default(25)
    .volatile()
    .description('Micro-batch window (ms) to coalesce concurrent MCP tool calls into a single DSH parallel batch.'),
  startupTimeoutMs: z
    .natural()
    .min(3000)
    .max(120000)
    .default(30000)
    .volatile()
    .description('Timeout (ms) for `agy acp` startup handshake and `session/new`.'),
  requestTimeoutMs: z
    .natural()
    .min(0)
    .max(3600000)
    .default(0)
    .volatile()
    .description('Optional per-turn prompt timeout in milliseconds (0 = no adapter-imposed timeout; defer to DSH cancellation).'),
  maxToolOutputBytes: z
    .natural()
    .min(0)
    .max(67108864)
    .default(0)
    .volatile()
    .description('Optional UTF-8 byte cap per tool output over the MCP bridge (0 = unlimited; defer to DSH pagination and spill handling).'),
  maxContextWindow: z
    .natural()
    .min(0)
    .max(2097152)
    .default(DEFAULT_MAX_CONTEXT_WINDOW)
    .volatile()
    .description('Cap on the context window advertised to DSH for every model without its own `contextWindow` in `models` (0 = uncapped raw model window).'),
  reasoning: ReasoningLevel
    .volatile()
    .description('Default reasoning effort for every model family whose `models` row sets none. Families without that level keep their own default.'),
  models: z
    .array(
      z.object({
        id: z
          .string()
          .required()
          .description('Model family ID as the catalog advertises it (for example gemini-4-neon).'),
        contextWindow: z
          .natural()
          .min(1)
          .max(2097152)
          .description('Optional absolute context window in tokens for this family; replaces maxContextWindow.'),
        reasoning: ReasoningLevel.description('Optional default reasoning effort for this family; replaces the provider-level reasoning.'),
      }),
    )
    .role('table')
    .default([])
    .volatile()
    .description('Model families to expose, in this order. Empty exposes every family agy advertises. Existing sessions keep running on any model.'),
  resumeSessions: z
    .boolean()
    .default(true)
    .volatile()
    .description('Resume a closed ACP session (session/resume, falling back to session/load) across worker restarts before rebuilding it from history.'),
  sessionRetentionDays: z
    .natural()
    .default(7)
    .volatile()
    .description('Days to keep AGY trajectory files inside the plugin-owned isolated data directory (0 disables age-based cleanup). Never touches ~/.gemini.'),
});

/** The `Config` output Cordis hands to `apply()`; volatile fields are live references that follow settings edits. */
export interface PluginConfig {
  providerId: string;
  providerName: Volatile<string>;
  agyPath: Volatile<string>;
  workingDirectory: Volatile<string>;
  idleMinutes: Volatile<number>;
  batchWindowMs: Volatile<number>;
  startupTimeoutMs: Volatile<number>;
  requestTimeoutMs: Volatile<number>;
  maxToolOutputBytes: Volatile<number>;
  maxContextWindow: Volatile<number>;
  reasoning: Volatile<AgyReasoningLevel | undefined>;
  models: Volatile<AgyModelRule[]>;
  resumeSessions: Volatile<boolean>;
  sessionRetentionDays: Volatile<number>;
}

/** Validate raw input through `Config` (the one validator) and resolve it; for programmatic use, since Cordis validates before `apply()`. */
export function resolveAgyAcpConfig(raw: Parameters<typeof Config>[0]): ResolvedAgyAcpConfig {
  return toResolvedAgyAcpConfig(Config(raw));
}

/** Resolve the already validated object Cordis handed `apply()`; every volatile field is read live, so call it per use, not once. */
export function toResolvedAgyAcpConfig(config: PluginConfig): ResolvedAgyAcpConfig {
  const reasoning = config.reasoning.get();
  return {
    providerId: config.providerId,
    providerName: config.providerName.get(),
    agyPath: config.agyPath.get() || undefined,
    workingDirectory: config.workingDirectory.get() || undefined,
    idleTtlMs: config.idleMinutes.get() * 60_000,
    batchWindowMs: config.batchWindowMs.get(),
    startupTimeoutMs: config.startupTimeoutMs.get(),
    requestTimeoutMs: config.requestTimeoutMs.get(),
    maxToolOutputBytes: config.maxToolOutputBytes.get(),
    maxContextWindow: config.maxContextWindow.get(),
    ...(reasoning ? { reasoning } : {}),
    models: dedupeModelRules(config.models.get()),
    resumeSessions: config.resumeSessions.get(),
    sessionRetentionDays: config.sessionRetentionDays.get(),
  };
}

/** Only the default provider name carries the discovered tier; a configured name is shown as written. */
export function providerDisplayName(providerName: string, tierName: string | undefined): string {
  return tierName && providerName === DEFAULT_PROVIDER_NAME ? `Antigravity (${tierName})` : providerName;
}

/** A family listed twice is exposed once, at its first position. */
function dedupeModelRules(rows: readonly AgyModelRule[]): AgyModelRule[] {
  const seen = new Set<string>();
  return rows.filter((row) => {
    if (seen.has(row.id)) return false;
    seen.add(row.id);
    return true;
  });
}
