import z from '@deepseek-ai/schemastery';
import { isVolatile } from '@deepseek-ai/cosmokit';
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
    .description('Optional working directory passed to `agy acp` (leave empty to use an isolated temp directory).'),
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

export type RawPluginConfig = Record<string, unknown>;

export function unwrapVolatileConfig(raw: RawPluginConfig = {}): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(raw).map(([key, value]) => [key, isVolatile(value) ? value.get() : value]),
  );
}

export function resolveAgyAcpConfig(raw: RawPluginConfig = {}): ResolvedAgyAcpConfig {
  const plain = unwrapVolatileConfig(raw);
  const providerId =
    typeof plain.providerId === 'string' && plain.providerId.trim()
      ? plain.providerId.trim()
      : DEFAULT_PROVIDER_ID;
  const providerName =
    typeof plain.providerName === 'string' && plain.providerName.trim()
      ? plain.providerName.trim()
      : DEFAULT_PROVIDER_NAME;
  const agyPath =
    typeof plain.agyPath === 'string' && plain.agyPath.trim() ? plain.agyPath.trim() : undefined;
  const workingDirectory =
    typeof plain.workingDirectory === 'string' && plain.workingDirectory.trim()
      ? plain.workingDirectory.trim()
      : undefined;

  const idleMinutes = Math.max(0, Number(plain.idleMinutes ?? 60));
  const idleTtlMs = Number.isFinite(idleMinutes) ? Math.round(idleMinutes * 60_000) : 3_600_000;
  const batchWindowMs = Math.min(500, Math.max(0, Number(plain.batchWindowMs ?? 25)));
  const startupTimeoutMs = Math.max(3000, Number(plain.startupTimeoutMs ?? 30_000) || 30_000);
  const requestTimeoutMs = Math.max(0, Number(plain.requestTimeoutMs ?? 0) || 0);
  const rawMaxBytes = Number(plain.maxToolOutputBytes ?? 0);
  const maxToolOutputBytes =
    Number.isFinite(rawMaxBytes) && rawMaxBytes > 0 ? Math.floor(rawMaxBytes) : 0;
  const rawMaxContextWindow = Number(plain.maxContextWindow ?? DEFAULT_MAX_CONTEXT_WINDOW);
  const maxContextWindow =
    Number.isFinite(rawMaxContextWindow) && rawMaxContextWindow >= 0
      ? Math.round(rawMaxContextWindow)
      : DEFAULT_MAX_CONTEXT_WINDOW;
  const models = parseModelRules(plain.models);
  const requestedLevel = plain.reasoning;
  const reasoning = isReasoningLevel(requestedLevel) ? requestedLevel : undefined;
  const resumeSessions = plain.resumeSessions !== false;
  const rawRetentionDays = Number(plain.sessionRetentionDays ?? 7);
  const sessionRetentionDays = Number.isFinite(rawRetentionDays) && rawRetentionDays > 0 ? Math.floor(rawRetentionDays) : 0;

  return {
    providerId,
    providerName,
    agyPath,
    workingDirectory,
    idleTtlMs,
    batchWindowMs,
    startupTimeoutMs,
    requestTimeoutMs,
    maxToolOutputBytes,
    maxContextWindow,
    ...(reasoning ? { reasoning } : {}),
    models,
    resumeSessions,
    sessionRetentionDays,
  };
}

function isReasoningLevel(value: unknown): value is AgyReasoningLevel {
  return typeof value === 'string' && (REASONING_LEVELS as readonly string[]).includes(value);
}

/** `models[]` rows with a usable ID; a family listed twice is exposed once, at its first position. */
function parseModelRules(raw: unknown): AgyModelRule[] {
  if (!Array.isArray(raw)) return [];
  const rules: AgyModelRule[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const { id, contextWindow, reasoning } = item as Record<string, unknown>;
    if (typeof id !== 'string' || !id.trim()) continue;
    if (rules.some((rule) => rule.id === id.trim())) continue;
    const window = Number(contextWindow);
    rules.push({
      id: id.trim(),
      ...(Number.isFinite(window) && window > 0 ? { contextWindow: Math.round(window) } : {}),
      ...(isReasoningLevel(reasoning) ? { reasoning } : {}),
    });
  }
  return rules;
}
