/** Recognized reasoning effort levels in ascending order of compute effort. */
export const EFFORT_ORDER = ['minimal', 'low', 'medium', 'high', 'extra', 'xhigh', 'max'] as const;
export type AgyEffortSlug = (typeof EFFORT_ORDER)[number];

/** Effort levels that may be configured as a default; the other slugs stay per-request only. */
export const REASONING_LEVELS = ['low', 'medium', 'high', 'xhigh'] as const;
export type AgyReasoningLevel = (typeof REASONING_LEVELS)[number];

/** One `models[]` row: a family pinned into the exposed catalog, at this position. */
export interface AgyModelRule {
  /** Family ID as the catalog advertises it (for example `gemini-4-neon`). */
  id: string;
  /** Absolute advertised window in tokens; replaces `maxContextWindow` for this family. */
  contextWindow?: number;
  /** Default effort for this family; falls back to the family's own default when it lacks the level. */
  reasoning?: AgyReasoningLevel;
}

/** Raw model entry advertised by `agy acp` in `session/new`. */
export interface AcpAvailableModel {
  modelId: string;
  name: string;
  description?: string;
}

/** Subscription tier metadata returned in `session/new._meta.antigravity.tier`. */
export interface AcpSubscriptionTier {
  id?: string;
  name?: string;
  upgradeUri?: string;
}

/** A model family with reasoning levels; `defaultEffort` is always one of `effortToRawModelId`'s keys. */
export interface EffortFamilyEntry {
  /** Family ID exposed in DSH (e.g. `gemini-4-carbon`). */
  id: string;
  /** Display name without effort suffix (e.g. `Gemini 4 Carbon`). */
  name: string;
  /** Description shown in model selectors. */
  description?: string;
  /** Effort slug (`low` | `medium` | `high` | `xhigh` …) to raw `agy` modelId; never empty. */
  effortToRawModelId: ReadonlyMap<AgyEffortSlug, string>;
  defaultEffort: AgyEffortSlug;
  contextWindow: number;
}

/** A model `agy` advertises under one raw ID with no reasoning levels; `id` is that raw ID. */
export interface StandaloneModelEntry {
  id: string;
  name: string;
  description?: string;
  contextWindow: number;
}

/** Grouped model family route exposed to DSH selectors and `resolveModel()`. */
export type CatalogModelEntry = EffortFamilyEntry | StandaloneModelEntry;

/** Snapshot of discovered models and account tier from `agy acp`. */
export interface CatalogSnapshot {
  updatedAt: number;
  tier?: AcpSubscriptionTier;
  rawModels: readonly AcpAvailableModel[];
  entries: readonly CatalogModelEntry[];
}

/** Content part accepted by ACP `session/prompt`. */
export type AcpPromptPart =
  | {
      type: 'text';
      text: string;
    }
  | {
      type: 'image';
      data: string;
      mimeType: string;
    };

/** Usage counters returned by ACP `session/prompt`. */
export interface AcpPromptUsage {
  inputTokens?: number;
  outputTokens?: number;
  cachedReadTokens?: number;
  cachedWriteTokens?: number;
  thoughtTokens?: number;
  totalTokens?: number;
}

/**
 * ACP `usage_update` as agy 1.6.4 sends it after every model call of a `session/prompt`:
 * `used` is that step's own token count (prompt + output), `size` the context window, and
 * `turnUsage` (`_meta.antigravity.turnUsage`) the running total over the whole prompt so far.
 */
export interface AcpUsageUpdate {
  used: number;
  size: number;
  turnUsage?: AcpPromptUsage;
}

/** Final response of ACP `session/prompt`. */
export interface AcpPromptResponse {
  stopReason?: string;
  usage?: AcpPromptUsage;
}

/** Content item returned inside an MCP `tools/call` response. */
export type McpToolResultContentItem =
  | {
      type: 'text';
      text: string;
    }
  | {
      type: 'image';
      data: string;
      mimeType: string;
    };

/** Payload accepted when settling a pending MCP `tools/call` invocation. */
export interface McpToolCallResolution {
  /** Non-empty: an empty tool output is normalized to one empty text item before it gets here. */
  content: readonly McpToolResultContentItem[];
  isError?: boolean;
}

/** Suspended MCP `tools/call` invocation awaiting DSH execution. */
export interface PendingMcpToolCall {
  /** Stable DSH tool call ID correlated across assistant and tool messages. */
  toolCallId: string;
  /** Unprefixed DSH tool name (exact match in `options.tools`). */
  toolName: string;
  /** Sanitized JSON string of tool arguments. */
  argumentsJson: string;
  /** Timestamp when the MCP bridge received this invocation. */
  receivedAt: number;
  /** Resolve the suspended HTTP MCP call back to `agy`. */
  resolve: (result: McpToolCallResolution) => void;
  /** Reject/abort the suspended HTTP MCP call when cancelled or torn down. */
  cancel: (reason?: string) => void;
}

/** Adapter-private state persisted inside DSH's `ReplayEnvelope.response`. */
export interface AgyReplayMetadata {
  version: 1;
  dshSessionId?: string;
  acpSessionId: string;
  rawModelId: string;
  lastAnchorId?: string;
  toolsFingerprint: string;
  historyPrefixDigest?: string;
}

/** Resolved runtime configuration for `AgyAcpAdapter`. */
export interface ResolvedAgyAcpConfig {
  providerId: string;
  providerName: string;
  agyPath?: string;
  workingDirectory?: string;
  idleTtlMs: number;
  batchWindowMs: number;
  startupTimeoutMs: number;
  requestTimeoutMs: number;
  maxToolOutputBytes: number;
  /** Cap on the advertised window of every family without an absolute `models[].contextWindow` (0 = uncapped). */
  maxContextWindow: number;
  /** Route-level default effort for families whose `models[]` row names none. */
  reasoning?: AgyReasoningLevel;
  /** Families exposed to DSH, in this order; empty exposes every family agy advertises. */
  models: readonly AgyModelRule[];
  resumeSessions: boolean;
  /** Age-based cleanup window for trajectory files in the isolated data directory (0 = off). */
  sessionRetentionDays: number;
  /**
   * Plugin-owned `--gemini-dir` root, injected by the host (`dshHomePath('cache', 'dsh-agy-native', 'gemini')`).
   * Absent only in programmatic use without a host; `agy` then writes its default `~/.gemini`.
   */
  geminiDir?: string;
}
