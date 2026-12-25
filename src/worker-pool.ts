import fs from 'node:fs';
import { EMPTY_RESPONSE_CODE, LlmError, ToolCallId } from '@deepseek-ai/dsh-llm';
import type {
  GenerateOptions,
  StreamChunk,
  TokenUsage,
  ToolSchema,
} from '@deepseek-ai/dsh-llm';
import { resolveAgyConversationDbPath, resolveAgyStateDir } from './agy-paths.js';
import { AcpWorkerClient, type AcpAgentCapabilitiesSummary, type AcpNewSessionResult, type AcpStreamCallbacks } from './acp-client.js';
import { isStaleHostSpawnError, resolveAgyBinary, supportsProcessPerSession } from './binary.js';
import type { AgyModelCatalog } from './catalog.js';
import { type AgyLogger, noopLogger, redactSensitive } from './logging.js';
import { AgyStorageGc, type GcSummary } from './storage-gc.js';
import {
  computeToolsFingerprint,
  type LoopbackMcpBridge,
  type McpSessionEndpoint,
} from './mcp-bridge.js';
import {
  buildIncrementalPromptParts,
  buildInitialTurnPromptParts,
  buildMcpToolResultContent,
  computeHistoryPrefixDigest,
  extractReplayMetadata,
  extractSystemPrompt,
  formatHarnessGuidelines,
  planSessionSync,
  type ImageBytesLoader,
} from './session-sync.js';
import {
  convertDshMessagesToAgySteps,
  hydrateAgyConversationDb,
  splitMessagesForTrajectorySync,
} from './trajectory-db.js';
import type {
  AcpPromptPart,
  AcpPromptResponse,
  AcpPromptUsage,
  AgyReplayMetadata,
  PendingMcpToolCall,
  ResolvedAgyAcpConfig,
} from './types.js';

type TurnQueueEvent =
  | { kind: 'thought'; text: string }
  | { kind: 'text'; text: string }
  /** The mailbox holds staged calls; the streaming step claims them itself. */
  | { kind: 'tool-staged' }
  | { kind: 'prompt-done'; response: AcpPromptResponse }
  | { kind: 'error'; error: Error }
  | { kind: 'aborted'; reason: Error };

class AsyncEventQueue<T> {
  readonly #items: T[] = [];
  readonly #waiters: Array<(result: IteratorResult<T>) => void> = [];
  #closed = false;

  push(item: T): void {
    if (this.#closed) return;
    const waiter = this.#waiters.shift();
    if (waiter) {
      waiter({ value: item, done: false });
    } else {
      this.#items.push(item);
    }
  }

  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    while (this.#waiters.length > 0) {
      const waiter = this.#waiters.shift()!;
      waiter({ value: undefined as unknown as T, done: true });
    }
  }

  async next(): Promise<IteratorResult<T>> {
    if (this.#items.length > 0) {
      return { value: this.#items.shift()!, done: false };
    }
    if (this.#closed) {
      return { value: undefined as unknown as T, done: true };
    }
    return new Promise<IteratorResult<T>>((resolve) => {
      this.#waiters.push(resolve);
    });
  }
}

async function waitForSqliteWalClear(dbPath: string, maxWaitMs = 800): Promise<void> {
  const walPath = `${dbPath}-wal`;
  const deadline = Date.now() + maxWaitMs;
  while (fs.existsSync(walPath) && Date.now() < deadline) {
    await new Promise<void>((r) => setTimeout(r, 25));
  }
}

export function mapAcpUsageToDsh(usage?: AcpPromptUsage): TokenUsage | undefined {
  if (!usage) return undefined;
  const inputTokens = Math.max(0, Math.round(usage.inputTokens ?? 0));
  const rawOutput = Math.max(0, Math.round(usage.outputTokens ?? 0));
  const cacheReadTokens =
    typeof usage.cachedReadTokens === 'number'
      ? Math.max(0, Math.round(usage.cachedReadTokens))
      : 0;
  const cacheWriteTokens =
    typeof usage.cachedWriteTokens === 'number'
      ? Math.max(0, Math.round(usage.cachedWriteTokens))
      : 0;
  const reasoningTokens =
    typeof usage.thoughtTokens === 'number'
      ? Math.max(0, Math.round(usage.thoughtTokens))
      : undefined;
  const knownPrompt = inputTokens + cacheReadTokens + cacheWriteTokens;
  const rawTotal =
    typeof usage.totalTokens === 'number' ? Math.max(0, Math.round(usage.totalTokens)) : undefined;
  // Preserve @deepseek-ai/dsh-token-meter invariants:
  // `reasoningTokens <= outputTokens` and `totalTokens === knownPrompt + outputTokens`.
  const outputTokens =
    reasoningTokens !== undefined &&
    reasoningTokens > 0 &&
    rawTotal !== undefined &&
    rawTotal === knownPrompt + rawOutput + reasoningTokens
      ? rawOutput + reasoningTokens
      : Math.max(rawOutput, reasoningTokens ?? 0);
  const totalTokens = knownPrompt + outputTokens;

  return {
    inputTokens,
    outputTokens,
    totalTokens,
    cacheReadTokens,
    cacheWriteTokens,
    ...(typeof reasoningTokens === 'number' ? { reasoningTokens } : {}),
  };
}

export const IMPLICIT_CACHE_TTL_MS = 3_300_000;

export interface InFlightTurnUsageState {
  emittedInput: number;
  emittedOutput: number;
  emittedCacheRead: number;
  emittedCacheWrite: number;
  emittedReasoning: number;
  emittedSteps: number;
  heuristicEmittedSteps: number;
  toolBatchCount: number;
  pendingStepUsed?: number;
  lastStepUsed?: number;
  authoritativeLastStepUsed?: number;
  finalStepObservedUsed?: number;
  compactionDetected?: boolean;
  estimatedPrevTotalTokens?: number;
  pendingInputDeltaTokens?: number;
}

export function createInFlightTurnUsageState(): InFlightTurnUsageState {
  return {
    emittedInput: 0,
    emittedOutput: 0,
    emittedCacheRead: 0,
    emittedCacheWrite: 0,
    emittedReasoning: 0,
    emittedSteps: 0,
    heuristicEmittedSteps: 0,
    toolBatchCount: 0,
  };
}

function estimatePromptPartsTokens(parts: readonly { type: string; text?: string }[]): number {
  let chars = 0;
  for (const part of parts) {
    if (part.type === 'text' && part.text) {
      chars += part.text.length;
    } else {
      chars += 1024;
    }
  }
  return Math.max(1, Math.ceil(chars / 4));
}

/**
 * Estimate single-step `TokenUsage` for an intermediate tool-calling step (`j < K`)
 * from ACP's real-time `usage_update.used` count (or prompt-delta fallback when omitted)
 * so DSH's context-occupancy meter reflects single-step context pressure while preserving
 * exact end-of-turn cumulative billing and cache-hit ratios.
 */
export function estimateIntermediateStepUsage(opts: {
  stepUsedTokens: number;
  emittedOutputChars: number;
  emittedThoughtChars?: number;
  cachedPromptBaseline: number;
  authoritative?: boolean;
}): { usage: TokenUsage; nextCachedPromptBaseline: number; compacted: boolean } {
  const stepUsed = Math.max(0, Math.round(opts.stepUsedTokens));
  const estOutput =
    stepUsed === 0
      ? 0
      : Math.min(
          Math.floor(stepUsed * 0.25),
          Math.max(1, Math.ceil(Math.max(0, opts.emittedOutputChars) / 4)),
        );
  const thoughtChars = Math.max(0, opts.emittedThoughtChars ?? 0);
  const totalOutChars = Math.max(1, opts.emittedOutputChars);
  const estReasoning =
    thoughtChars > 0 && estOutput > 0
      ? Math.min(estOutput, Math.max(1, Math.round((estOutput * thoughtChars) / totalOutChars)))
      : 0;
  const stepPrompt = Math.max(0, stepUsed - estOutput);
  const baseline = Math.max(0, Math.round(opts.cachedPromptBaseline));

  // Detect mid-session / mid-turn internal `agy` `CHECKPOINT` compaction where prompt size
  // drops sharply (>30% drop from a >=16k baseline): the compacted summary invalidates the
  // old prefix cache on its first step and establishes `stepPrompt` as the new baseline.
  const compacted =
    baseline >= 16_000 && stepPrompt > 0 && stepPrompt < Math.floor(baseline * 0.7);
  const stepCacheRead = compacted ? 0 : Math.min(stepPrompt, baseline);
  const stepInput = stepPrompt - stepCacheRead;
  // When `stepUsedTokens` came from an authoritative `usage_update` frame, anchor directly to
  // `stepPrompt` so any prior heuristic overshoot cannot ratchet `#cachedPromptBaseline` upward.
  const nextCachedPromptBaseline =
    compacted || opts.authoritative ? stepPrompt : Math.max(baseline, stepPrompt);

  return {
    usage: {
      inputTokens: stepInput,
      outputTokens: estOutput,
      totalTokens: stepPrompt + estOutput,
      cacheReadTokens: stepCacheRead,
      cacheWriteTokens: 0,
      ...(opts.emittedThoughtChars !== undefined ? { reasoningTokens: estReasoning } : {}),
    },
    nextCachedPromptBaseline,
    compacted,
  };
}

/**
 * Reconcile ACP's cumulative `session/prompt` end-of-turn usage against intermediate
 * step usages emitted during tool loops so that:
 * 1. Across steps `1..K`, `sum(step.usage)` equals ACP's cumulative turn totals (including cache hit %);
 * 2. Final step `K` reports only step `K`'s single-step prompt size (avoiding `K × context` 100% spikes).
 */
export function reconcileFinalStepUsage(
  rawUsage: AcpPromptUsage | undefined,
  turnState: InFlightTurnUsageState | undefined,
): { usage: TokenUsage | undefined; nextCachedPromptBaseline: number } {
  const full = mapAcpUsageToDsh(rawUsage);
  if (!full) {
    return { usage: undefined, nextCachedPromptBaseline: 0 };
  }

  const fullCacheRead = full.cacheReadTokens ?? 0;
  const fullCacheWrite = full.cacheWriteTokens ?? 0;
  const fullInput = full.inputTokens;
  const fullOutput = full.outputTokens;
  const fullPrompt = fullInput + fullCacheRead + fullCacheWrite;
  const totalSteps = (turnState?.toolBatchCount ?? 0) + 1;

  if (!turnState || totalSteps <= 1) {
    // Even with zero MCP tool batches, `agy` can execute hidden internal steps (e.g., built-in
    // `read_file` for native `<hush-audio>` or an internal `CHECKPOINT`) whose cumulative prompt
    // totals are ~2x the true single-step context window. Anchor to ACP's live `usage_update`
    // whenever `fullPrompt` spikes >1.35x above the observed single-step prompt.
    const observedPrompt =
      turnState?.finalStepObservedUsed && turnState.finalStepObservedUsed > 0
        ? Math.max(0, Math.round(turnState.finalStepObservedUsed - fullOutput))
        : undefined;
    if (
      observedPrompt !== undefined &&
      observedPrompt >= 8_000 &&
      fullPrompt > Math.round(observedPrompt * 1.35)
    ) {
      const scale = observedPrompt / fullPrompt;
      const stepCacheRead = Math.round(fullCacheRead * scale);
      const stepCacheWrite = Math.round(fullCacheWrite * scale);
      const stepInput = Math.max(0, observedPrompt - stepCacheRead - stepCacheWrite);
      return {
        usage: {
          ...full,
          inputTokens: stepInput,
          cacheReadTokens: stepCacheRead,
          cacheWriteTokens: stepCacheWrite,
          totalTokens: observedPrompt + fullOutput,
        },
        nextCachedPromptBaseline: observedPrompt,
      };
    }
    return {
      usage: full,
      nextCachedPromptBaseline: fullPrompt,
    };
  }

  if (turnState.emittedSteps === 0) {
    const targetPrompt =
      turnState.lastStepUsed && turnState.lastStepUsed > 0
        ? Math.min(
            fullPrompt,
            Math.max(0, Math.round(turnState.lastStepUsed - fullOutput / totalSteps)),
          )
        : Math.round(fullPrompt / totalSteps);
    const scale = fullPrompt > 0 ? targetPrompt / fullPrompt : 0;
    const stepCacheRead = Math.round(fullCacheRead * scale);
    const stepCacheWrite = Math.round(fullCacheWrite * scale);
    const stepInput = Math.max(0, targetPrompt - stepCacheRead - stepCacheWrite);
    const stepOutput = Math.round(fullOutput / totalSteps);
    const stepReasoning =
      typeof full.reasoningTokens === 'number'
        ? Math.min(stepOutput, Math.round(full.reasoningTokens / totalSteps))
        : undefined;
    return {
      usage: {
        inputTokens: stepInput,
        outputTokens: stepOutput,
        totalTokens: targetPrompt + stepOutput,
        cacheReadTokens: stepCacheRead,
        cacheWriteTokens: stepCacheWrite,
        ...(stepReasoning !== undefined ? { reasoningTokens: stepReasoning } : {}),
      },
      nextCachedPromptBaseline: targetPrompt,
    };
  }

  const remOutput = Math.max(0, fullOutput - turnState.emittedOutput);
  const finalObservedPrompt =
    turnState.finalStepObservedUsed && turnState.finalStepObservedUsed > 0
      ? Math.max(0, Math.round(turnState.finalStepObservedUsed - remOutput))
      : undefined;

  const emittedPrompt =
    turnState.emittedInput + turnState.emittedCacheRead + turnState.emittedCacheWrite;
  const missedIntermediateSteps = Math.max(0, turnState.toolBatchCount - turnState.emittedSteps);
  let targetPrompt = Math.max(0, fullPrompt - emittedPrompt);
  if (missedIntermediateSteps > 0) {
    targetPrompt =
      turnState.lastStepUsed && turnState.lastStepUsed > 0
        ? Math.min(targetPrompt, Math.round(turnState.lastStepUsed))
        : Math.round(targetPrompt / (missedIntermediateSteps + 1));
  }
  // If `agy` executed a hidden internal step during the turn (e.g., an internal `CHECKPOINT`
  // summarization call OR a built-in `read_file` call for `<hush-audio>` that bypasses the MCP
  // bridge), `fullPrompt - emittedPrompt` includes that hidden step's full context alongside the
  // final step (~2x context spike). Clamp to the single-step reference when a genuine cliff or
  // >1.35x hidden-step spike is detected, while preserving 100% exact totals on normal turns.
  const avgEmittedStepPrompt =
    turnState.emittedSteps > 0 ? emittedPrompt / turnState.emittedSteps : 0;
  const referenceStepCap =
    finalObservedPrompt !== undefined && finalObservedPrompt > 0
      ? finalObservedPrompt
      : turnState.authoritativeLastStepUsed && turnState.authoritativeLastStepUsed > remOutput
        ? Math.round(turnState.authoritativeLastStepUsed - remOutput)
        : undefined;
  const checkpointCliff =
    Boolean(turnState.compactionDetected) ||
    (avgEmittedStepPrompt >= 16_000 &&
      finalObservedPrompt !== undefined &&
      finalObservedPrompt > 0 &&
      finalObservedPrompt < Math.floor(avgEmittedStepPrompt * 0.7));
  const hiddenInternalStepSpike =
    turnState.heuristicEmittedSteps === 0 &&
    referenceStepCap !== undefined &&
    referenceStepCap >= 8_000 &&
    targetPrompt > Math.round(referenceStepCap * 1.35);
  if (
    referenceStepCap !== undefined &&
    referenceStepCap > 0 &&
    ((checkpointCliff && targetPrompt > Math.round(referenceStepCap * 1.25)) ||
      hiddenInternalStepSpike)
  ) {
    targetPrompt = referenceStepCap;
  }

  let remInput = Math.max(0, fullInput - turnState.emittedInput);
  let remCacheRead = Math.max(0, fullCacheRead - turnState.emittedCacheRead);
  let remCacheWrite = Math.max(0, fullCacheWrite - turnState.emittedCacheWrite);
  const remPromptSum = remInput + remCacheRead + remCacheWrite;

  if (remPromptSum > targetPrompt && remPromptSum > 0) {
    const scale = targetPrompt / remPromptSum;
    remCacheRead = Math.round(remCacheRead * scale);
    remCacheWrite = Math.round(remCacheWrite * scale);
    remInput = Math.max(0, targetPrompt - remCacheRead - remCacheWrite);
  }

  // Prevent final-step `pressureTokens` from collapsing to 0 when intermediate heuristic sub-steps
  // (e.g. split tool dispatches or mid-turn checkpoint resets) already over-emitted cumulative buckets.
  const referenceSingleStepPrompt =
    finalObservedPrompt ??
    (turnState.lastStepUsed && turnState.lastStepUsed > remOutput
      ? Math.round(turnState.lastStepUsed - remOutput)
      : 0);
  if (
    referenceSingleStepPrompt > 0 &&
    remInput + remCacheRead + remCacheWrite < Math.floor(referenceSingleStepPrompt * 0.5)
  ) {
    const cacheReadShare = fullPrompt > 0 ? fullCacheRead / fullPrompt : 0;
    const cacheWriteShare = fullPrompt > 0 ? fullCacheWrite / fullPrompt : 0;
    remCacheRead = Math.round(referenceSingleStepPrompt * cacheReadShare);
    remCacheWrite = Math.round(referenceSingleStepPrompt * cacheWriteShare);
    remInput = Math.max(0, referenceSingleStepPrompt - remCacheRead - remCacheWrite);
  }

  const stepPrompt = remInput + remCacheRead + remCacheWrite;
  const remReasoning =
    typeof full.reasoningTokens === 'number'
      ? Math.min(remOutput, Math.max(0, full.reasoningTokens - turnState.emittedReasoning))
      : turnState.emittedSteps > 0
        ? 0
        : undefined;

  const observedFinalPrompt =
    finalObservedPrompt && finalObservedPrompt > 0
      ? finalObservedPrompt
      : turnState.lastStepUsed && turnState.lastStepUsed > remOutput
        ? Math.max(stepPrompt, Math.round(turnState.lastStepUsed - remOutput))
        : stepPrompt;

  return {
    usage: {
      inputTokens: remInput,
      outputTokens: remOutput,
      totalTokens: stepPrompt + remOutput,
      cacheReadTokens: remCacheRead,
      cacheWriteTokens: remCacheWrite,
      ...(remReasoning !== undefined ? { reasoningTokens: remReasoning } : {}),
    },
    nextCachedPromptBaseline: stepPrompt > 0 || fullCacheRead > 0 ? observedFinalPrompt : 0,
  };
}

/** Ask a running host why it can no longer spawn new workers; overridable so tests can simulate staleness. */
export type HostStaleReasonProbe = (client: AcpWorkerClient) => string | undefined;

/**
 * Owns the ACP transport that serves *new* sessions plus any retiring hosts still serving
 * their last sessions. A host is retired when its binary was replaced on disk (every new
 * worker would fail with `-32603 fork/exec`) or when `session/new` failed that way; the
 * sessions already running on it keep going until their runtimes release them.
 */
export class SharedTransport {
  #current?: AcpWorkerClient;
  #opening?: Promise<AcpWorkerClient>;
  #closed = false;
  /** runtime -> host it currently drives its sessions through. */
  readonly #bindings = new Map<object, AcpWorkerClient>();
  /** retiring host -> number of bound runtimes still using it. */
  readonly #retiring = new Map<AcpWorkerClient, number>();
  readonly #logger: AgyLogger;
  readonly #staleProbe: HostStaleReasonProbe;

  constructor(opts: { logger?: AgyLogger; staleProbe?: HostStaleReasonProbe } = {}) {
    this.#logger = opts.logger ?? noopLogger;
    this.#staleProbe = opts.staleProbe ?? ((client) => client.hostStaleReason);
  }

  /** A host is open or opening on this transport, so its files (summaries index) are in use. */
  get hasHost(): boolean {
    return this.#current !== undefined || this.#opening !== undefined;
  }

  /** The host that accepts new sessions, replacing a dead or stale one. */
  async get(cfg: ResolvedAgyAcpConfig): Promise<AcpWorkerClient> {
    if (this.#closed) throw new Error('ACP transport disposed');
    if (this.#opening) return this.#opening;
    const current = this.#current;
    if (current?.alive && !this.probeAndRetire(current)) return current;
    this.#opening = this.#open(cfg).finally(() => {
      this.#opening = undefined;
    });
    return this.#opening;
  }

  /**
   * Ask the probe whether `client` can still spawn workers; retire it when it cannot.
   * Returns whether the host was retired. Sessions already running on it are unaffected.
   */
  probeAndRetire(client: AcpWorkerClient): boolean {
    const stale = this.#staleProbe(client);
    if (stale === undefined) return false;
    this.retire(client, stale);
    return true;
  }

  /** Record that `runtime` drives its sessions through `client`. */
  bind(runtime: object, client: AcpWorkerClient): void {
    const previous = this.#bindings.get(runtime);
    if (previous === client) return;
    this.#bindings.set(runtime, client);
    if (previous) this.#unrefRetiring(previous);
    const count = this.#retiring.get(client);
    if (count !== undefined) this.#retiring.set(client, count + 1);
  }

  /** `runtime` no longer uses any host (disposed, or about to move to another host). */
  unbind(runtime: object): void {
    const previous = this.#bindings.get(runtime);
    if (!previous) return;
    this.#bindings.delete(runtime);
    this.#unrefRetiring(previous);
  }

  /**
   * Stop sending new sessions to `client`. A host nobody is bound to is shut down at
   * once; otherwise it keeps serving its sessions and exits when the last runtime leaves.
   */
  retire(client: AcpWorkerClient, reason: string): void {
    if (this.#retiring.has(client)) return;
    this.#logger.warn(
      `retiring agy host pid=${client.pid} version=${client.agentVersion ?? '?'}: ${reason}`,
    );
    this.#retiring.set(client, 0);
    if (this.#current === client) this.#current = undefined;
    for (const bound of this.#bindings.values()) {
      if (bound === client) this.#retiring.set(client, (this.#retiring.get(client) ?? 0) + 1);
    }
    if ((this.#retiring.get(client) ?? 0) === 0) this.#shutdownRetired(client, 'no sessions remain');
  }

  async dispose(): Promise<void> {
    this.#closed = true;
    await this.#opening?.catch(() => {});
    this.#bindings.clear();
    const hosts = [...this.#retiring.keys(), ...this.#current ? [this.#current] : []];
    this.#retiring.clear();
    this.#current = undefined;
    await Promise.allSettled(hosts.map((host) => host.dispose()));
  }

  async #open(cfg: ResolvedAgyAcpConfig): Promise<AcpWorkerClient> {
    const previous = this.#current;
    this.#current = undefined;
    if (previous && !this.#retiring.has(previous)) await previous.dispose();
    const agyPath = resolveAgyBinary(cfg.agyPath);
    const extraArgs = (await supportsProcessPerSession(agyPath)) ? ['--process-per-session'] : [];
    const client = new AcpWorkerClient({
      agyPath,
      cwd: cfg.workingDirectory,
      startupTimeoutMs: cfg.startupTimeoutMs,
      extraArgs,
      geminiDir: cfg.geminiDir,
    });
    client.onFatalClose = (error, host) => this.#handleFatalClose(error, host);
    this.#current = client;
    try {
      await client.start();
      this.#logger.info(
        `agy host started pid=${client.pid} version=${client.agentVersion ?? '?'} exe=${agyPath}${extraArgs.length ? ` args=${extraArgs.join(' ')}` : ''}`,
      );
      return client;
    } catch (error) {
      await client.dispose();
      throw error;
    }
  }

  #handleFatalClose(error: Error, host: AcpWorkerClient): void {
    this.#logger.error(
      `agy host pid=${host.pid} version=${host.agentVersion ?? '?'} closed: ${redactSensitive(error.message)}`,
    );
    if (this.#current === host) this.#current = undefined;
    this.#retiring.delete(host);
  }

  #unrefRetiring(client: AcpWorkerClient): void {
    const count = this.#retiring.get(client);
    if (count === undefined) return;
    if (count <= 1) this.#shutdownRetired(client, 'last session released');
    else this.#retiring.set(client, count - 1);
  }

  #shutdownRetired(client: AcpWorkerClient, why: string): void {
    this.#retiring.delete(client);
    this.#logger.info(`closing retired agy host pid=${client.pid}: ${why}`);
    void client.dispose();
  }
}

/** Session-local stream, bridge and replay state. */
export class SessionRuntime {
  readonly id: string;
  readonly #getConfig: () => ResolvedAgyAcpConfig;
  readonly #mcpBridge: LoopbackMcpBridge;
  readonly #catalog: AgyModelCatalog;
  readonly #loadImage?: ImageBytesLoader;

  readonly #transport: SharedTransport;
  readonly #ownsTransport: boolean;
  readonly #onIdle?: () => void;
  readonly #logger: AgyLogger;
  readonly #storageGc: AgyStorageGc;
  readonly #oneShot: boolean;
  #client?: AcpWorkerClient;
  #endpoint?: McpSessionEndpoint;
  #activeAcpSessionId?: string;
  #activeRawModelId?: string;
  #lastToolsFingerprint?: string;
  #lastHistoryPrefixDigest?: string;
  #cachedPromptBaseline = 0;
  #inFlightPrompt?: Promise<AcpPromptResponse>;
  #inFlightTurnUsage?: InFlightTurnUsageState;
  /**
   * Abort listener kept armed across the gap where DSH executes the tool calls a step
   * just yielded. Without it a user abort in that gap leaves the ACP prompt and the
   * suspended MCP calls alive until the idle timer eventually reclaims them.
   */
  #gapAbort?: { signal: AbortSignal; listener: () => void };
  /** Teardown a gap abort started after its turn ended; the next turn waits for it. */
  #pendingGapAbort?: Promise<void>;
  /** Pending tool turns get exactly one idle grace period before the idle timer reclaims them. */
  #pendingIdleSkipped = false;

  #busy = false;
  #lastUsedAt = Date.now();
  #idleTimer?: NodeJS.Timeout;
  #boundKey?: string;

  constructor(opts: {
    id: string;
    transport?: SharedTransport;
    onIdle?: () => void;
    getConfig: () => ResolvedAgyAcpConfig;
    mcpBridge: LoopbackMcpBridge;
    catalog: AgyModelCatalog;
    loadImage?: ImageBytesLoader;
    logger?: AgyLogger;
    /** File-system cleanup of the isolated AGY data directory (red-lined when not isolated). */
    storageGc: AgyStorageGc;
    /** Auxiliary / unkeyed slot: its ACP session is discarded with its files once the turn ends. */
    oneShot?: boolean;
  }) {
    this.id = opts.id;
    this.#transport = opts.transport ?? new SharedTransport();
    this.#ownsTransport = !opts.transport;
    this.#onIdle = opts.onIdle;
    this.#getConfig = opts.getConfig;
    this.#mcpBridge = opts.mcpBridge;
    this.#catalog = opts.catalog;
    this.#loadImage = opts.loadImage;
    this.#logger = opts.logger ?? noopLogger;
    this.#storageGc = opts.storageGc;
    this.#oneShot = opts.oneShot ?? false;
  }

  get busy(): boolean {
    return this.#busy;
  }

  get hasPendingToolTurn(): boolean {
    return Boolean(this.#inFlightPrompt && (this.#endpoint?.pendingCount ?? 0) > 0);
  }

  get lastUsedAt(): number {
    return this.#lastUsedAt;
  }

  get boundKey(): string | undefined {
    return this.#boundKey;
  }

  setBoundKey(key: string | undefined): void {
    this.#boundKey = key;
  }

  get activeAcpSessionId(): string | undefined {
    return this.#activeAcpSessionId;
  }

  /** Ensure `agy` is started and fetch catalog models via a lightweight probe session if needed. */
  async probeCatalog(): Promise<AcpAgentCapabilitiesSummary> {
    const cfg = this.#getConfig();
    const client = await this.#ensureClient(cfg);
    const caps = await client.start();
    await this.#ensureCatalog(cfg);
    this.#scheduleIdleTimer(cfg.idleTtlMs);
    return caps;
  }

  async *streamTurn(options: GenerateOptions<string>): AsyncGenerator<StreamChunk> {
    if (options.signal?.aborted) {
      throw options.signal.reason ?? new Error('Request aborted before start');
    }
    // A gap abort may still be closing the previous turn's session: never race it.
    await this.#pendingGapAbort;

    this.#clearIdleTimer();
    this.#busy = true;
    this.#disarmGapAbort();
    this.#pendingIdleSkipped = false;
    const now = Date.now();
    // Cloud Code implicit prompt caches on warm ACP sessions routinely survive 15–55 minutes.
    // Clearing at 4.5 minutes caused irreversible `uncachedInputTokens` spikes on step 1 of resumed loops.
    if (now - this.#lastUsedAt > IMPLICIT_CACHE_TTL_MS) {
      this.#cachedPromptBaseline = 0;
    }
    this.#lastUsedAt = now;

    const cfg = this.#getConfig();
    // A pending tool continuation belongs to the model that started the prompt.
    let targetRawModelId: string;
    const toolsFp = computeToolsFingerprint(options.tools);
    const systemPrompt = extractSystemPrompt(options.messages, options.system);

    try {
      let client = await this.#ensureClient(cfg);

      const pendingIds = this.#endpoint?.getDispatchedCallIds() ?? new Set<string>();
      const syncPlan = planSessionSync({
        messages: options.messages,
        explicitSystem: options.system,
        activeAcpSessionId: this.#activeAcpSessionId,
        lastToolsFingerprint: this.#lastToolsFingerprint,
        currentToolsFingerprint: toolsFp,
        lastHistoryPrefixDigest: this.#lastHistoryPrefixDigest,
        pendingToolCallIds: pendingIds,
        // Auxiliary requests never re-enter a conversation's ACP session: they run on their
        // own one-shot session built from the complete messages DSH passed.
        allowResumeFromReplay: cfg.resumeSessions && !!options.sessionId && options.purpose === undefined,
        dshSessionId: options.sessionId,
      });

      const priorWarmSessionId = this.#activeAcpSessionId;
      // A cold rebuild supersedes the warm session for good: once closed, its trajectory has no
      // reader left (an aborted-but-resumable session is kept for `session/resume`).
      const supersededSessionId = syncPlan.kind === 'cold-full-replay' ? priorWarmSessionId : undefined;
      if (syncPlan.kind !== 'resolve-pending-tools') {
        const replace = syncPlan.kind !== 'warm-incremental';
        await this.#abortInFlightTurn(replace);
        if (supersededSessionId) await this.#storageGc.deleteSessionFiles([supersededSessionId]);
        if (replace || !this.#activeAcpSessionId) {
          this.#endpoint?.dispose();
          this.#endpoint = undefined;
        }
      }
      let endpoint = await this.#ensureEndpoint(cfg, options.tools);
      let resumed = false;
      const reloadSessionId =
        syncPlan.kind === 'resume-incremental'
          ? syncPlan.resumeAcpSessionId
          : syncPlan.kind === 'warm-incremental' && !this.#activeAcpSessionId
            ? priorWarmSessionId
            : undefined;
      const caps = client.capabilities;
      if (reloadSessionId && (caps?.resumeSession || caps?.loadSession)) {
        try {
          const resumeDbPath = resolveAgyConversationDbPath(reloadSessionId, { geminiDir: cfg.geminiDir });
          if (fs.existsSync(resumeDbPath)) {
            await waitForSqliteWalClear(resumeDbPath);
          }
          // session/resume re-attaches without replaying history and honours the endpoint passed
          // here (verified against agy 1.6.4); session/load stays as the fallback.
          if (caps?.resumeSession) {
            await client.resumeSession({ sessionId: reloadSessionId, endpoint, cwd: cfg.workingDirectory });
          } else {
            await client.loadSession({ sessionId: reloadSessionId, endpoint, cwd: cfg.workingDirectory });
          }
          this.#activeAcpSessionId = reloadSessionId;
          this.#activeRawModelId = undefined;
          resumed = true;
        } catch (error) {
          // An existing trajectory is never patched in place. Fall back to a clean cold
          // rebuild (fresh session + history conversion) and say why.
          this.#logger.warn(
            `ACP session ${reloadSessionId} could not be resumed (${redactSensitive(error instanceof Error ? error.message : String(error))}); falling back to cold rebuild`,
          );
          // Even a timed-out load may have received the URL. Revoke it before trajectory rebuild.
          endpoint.dispose();
          this.#endpoint = undefined;
          endpoint = await this.#ensureEndpoint(cfg, options.tools);
        }
      }
      const queue = new AsyncEventQueue<TurnQueueEvent>();
      let detachStaged = endpoint.onStagedCalls(() => {
        queue.push({ kind: 'tool-staged' });
      });

      const callbacks: AcpStreamCallbacks = {
        onThoughtDelta: (text) => queue.push({ kind: 'thought', text }),
        onTextDelta: (text) => queue.push({ kind: 'text', text }),
        onUsageUpdate: (used, size) => {
          this.#catalog.recordContextWindow(targetRawModelId, size);
          if (used > 0 && this.#inFlightTurnUsage) {
            this.#inFlightTurnUsage.pendingStepUsed = used;
            this.#inFlightTurnUsage.lastStepUsed = used;
            this.#inFlightTurnUsage.authoritativeLastStepUsed = used;
            this.#inFlightTurnUsage.finalStepObservedUsed = used;
          }
        },
      };

      let cancelSent = false;
      const onAbort = () => {
        const reason =
          options.signal?.reason instanceof Error
            ? options.signal.reason
            : new Error(String(options.signal?.reason ?? 'Request aborted'));
        if (this.#activeAcpSessionId) {
          cancelSent = true;
          client.cancelPrompt(this.#activeAcpSessionId);
        }
        endpoint.cancelAllPending(reason.message);
        queue.push({
          kind: 'aborted',
          reason: new LlmError(`Antigravity turn aborted: ${reason.message}`, 'ABORTED', { cause: reason }),
        });
      };
      options.signal?.addEventListener('abort', onAbort, { once: true });

      let delivered = false;
      try {
        if (syncPlan.kind === 'resolve-pending-tools' && this.#inFlightPrompt) {
          if (!this.#activeRawModelId) throw new Error('Missing active model for pending prompt');
          targetRawModelId = this.#activeRawModelId;
          client.setStreamCallbacks(this.#activeAcpSessionId!, callbacks);
          this.#attachPromptCompletion(this.#inFlightPrompt, queue);
          let resolvedChars = 0;
          for (const res of syncPlan.resolutions) {
            const content = await buildMcpToolResultContent({
              content: res.content,
              trailingNotes: res.trailingNotes,
              loadImage: this.#loadImage,
              signal: options.signal,
            });
            // Only calls DSH was actually handed can take a result; anything else means the
            // call was never claimed or its HTTP client already left, and must not pass silently.
            if (endpoint.resolveToolCall(res.toolCallId, { content, isError: res.isError }) !== 'resolved') {
              this.#logger.warn(
                `tool result for ${res.toolCallId} could not be delivered: the call is no longer claimed by this session`,
              );
              continue;
            }
            for (const item of content) {
              resolvedChars += item.type === 'text' ? item.text.length : 1024;
            }
          }
          if (this.#inFlightTurnUsage) {
            this.#inFlightTurnUsage.pendingInputDeltaTokens = Math.max(
              1,
              Math.ceil(resolvedChars / 4),
            );
          }
        } else {
          const routingBridgeToolNames =
            options.purpose !== undefined && !endpoint.hasTools
              ? undefined
              : endpoint.bridgeToolNames;

          let latestAnchorMeta: AgyReplayMetadata | undefined;
          for (let i = options.messages.length - 1; i >= 0; i--) {
            const candidate = extractReplayMetadata(options.messages[i]!);
            if (candidate) {
              latestAnchorMeta = candidate;
              break;
            }
          }
          const restoreBaselineFromAnchor = (acpSessionId: string) => {
            if (
              this.#cachedPromptBaseline === 0 &&
              latestAnchorMeta?.acpSessionId === acpSessionId &&
              typeof latestAnchorMeta.cachedPromptBaseline === 'number' &&
              latestAnchorMeta.cachedPromptBaseline > 0 &&
              typeof latestAnchorMeta.baselineUpdatedAt === 'number' &&
              now - latestAnchorMeta.baselineUpdatedAt <= IMPLICIT_CACHE_TTL_MS
            ) {
              this.#cachedPromptBaseline = latestAnchorMeta.cachedPromptBaseline;
            }
          };

          let promptParts: AcpPromptPart[] | undefined;
          const incremental = this.#activeAcpSessionId && (
            syncPlan.kind === 'warm-incremental' || (syncPlan.kind === 'resume-incremental' && resumed)
          );
          const fresh = incremental ? undefined : await this.#openFreshSession(cfg, options.tools);
          // A retired host may have been replaced under us while opening the session: that
          // disposes our endpoint along with its staged listener, so rebind to the live one.
          client = this.#client!;
          if (endpoint !== this.#endpoint) {
            detachStaged();
            endpoint = this.#endpoint!;
            detachStaged = endpoint.onStagedCalls(() => {
              queue.push({ kind: 'tool-staged' });
            });
          }
          targetRawModelId = await this.#selectModel(client, options, cfg, fresh);
          if (incremental) {
            restoreBaselineFromAnchor(this.#activeAcpSessionId!);
            promptParts = await buildIncrementalPromptParts({
              tailMessages: syncPlan.tailMessages,
              priorSystemPrompt: syncPlan.priorSystemPrompt,
              loadImage: this.#loadImage,
              signal: options.signal,
            });
            if (resumed) {
              const routing = formatHarnessGuidelines(undefined, routingBridgeToolNames ?? false);
              if (routing) promptParts.unshift({ type: 'text', text: routing });
            }
          } else {
            const split = splitMessagesForTrajectorySync(options.messages);
            const convertedSteps = split.hasPriorTurns
              ? convertDshMessagesToAgySteps({
                  historyMessages: split.historyMessages,
                  explicitSystem: options.system,
                  tools: options.tools,
                  bridgeToolNames: routingBridgeToolNames ?? false,
                })
              : [];

            if (convertedSteps.length > 0) {
              if (!client.capabilities?.loadSession || !this.#activeAcpSessionId) {
                throw new Error(
                  'Cannot rebuild multi-turn history: agy ACP session/load capability is unavailable.',
                );
              }
              const freshSessionId = this.#activeAcpSessionId;
              const dbPath = resolveAgyConversationDbPath(freshSessionId, { geminiDir: cfg.geminiDir });
              if (!fs.existsSync(dbPath)) {
                throw new Error(
                  `Cannot rebuild multi-turn history: expected agy SQLite trajectory database at ${dbPath}.`,
                );
              }
              await client.closeSession(freshSessionId);
              this.#clearActiveSessionState();
              await waitForSqliteWalClear(dbPath);
              hydrateAgyConversationDb({
                dbPath,
                sessionId: freshSessionId,
                steps: convertedSteps,
              });
              await client.loadSession({
                sessionId: freshSessionId,
                endpoint,
                cwd: cfg.workingDirectory,
              });
              await client.setModel(freshSessionId, targetRawModelId);
              this.#activeAcpSessionId = freshSessionId;
              this.#activeRawModelId = targetRawModelId;

              const priorSystemPrompt = extractSystemPrompt(
                options.messages,
                options.system,
                split.historyMessages.length,
              );
              promptParts = await buildIncrementalPromptParts({
                tailMessages: split.tailMessages,
                priorSystemPrompt,
                loadImage: this.#loadImage,
                signal: options.signal,
              });
              if (options.purpose !== 'compaction') {
                const routing = formatHarnessGuidelines(
                  undefined,
                  routingBridgeToolNames ?? false,
                );
                if (routing) promptParts.unshift({ type: 'text', text: routing });
              }
            } else {
              promptParts = await buildInitialTurnPromptParts({
                messages: options.messages,
                systemPrompt,
                bridgeToolNames: routingBridgeToolNames,
                loadImage: this.#loadImage,
                signal: options.signal,
              });
            }
          }

          const turnUsage = createInFlightTurnUsageState();
          turnUsage.estimatedPrevTotalTokens = this.#cachedPromptBaseline;
          turnUsage.pendingInputDeltaTokens = estimatePromptPartsTokens(promptParts);
          this.#inFlightTurnUsage = turnUsage;
          if (options.signal?.aborted) throw options.signal.reason;
          client.setStreamCallbacks(this.#activeAcpSessionId!, callbacks);
          const promptPromise = client.prompt(
            this.#activeAcpSessionId!,
            promptParts,
            cfg.requestTimeoutMs > 0 ? cfg.requestTimeoutMs : undefined,
          );
          this.#inFlightPrompt = promptPromise;
          promptPromise.then(
            () => {
              if (this.#inFlightPrompt === promptPromise) {
                this.#inFlightPrompt = undefined;
              }
            },
            () => {
              if (this.#inFlightPrompt === promptPromise) {
                this.#inFlightPrompt = undefined;
              }
            },
          );
          this.#attachPromptCompletion(promptPromise, queue);
        }

        // Stream events out as DSH StreamChunks
        let nextBlockIndex = 0;
        let stepOutputChars = 0;
        let stepThoughtChars = 0;
        let hasVisibleText = false;
        let pendingLeadingWhitespace = '';
        let openBlock:
          | { index: number; type: 'reasoning' | 'text'; text: string }
          | undefined;

        const closeOpenBlock = (): StreamChunk | undefined => {
          if (!openBlock) return undefined;
          const chunk: StreamChunk = {
            type: 'block-end',
            index: openBlock.index,
            block:
              openBlock.type === 'reasoning'
                ? { type: 'reasoning', text: openBlock.text }
                : { type: 'text', text: openBlock.text },
          };
          openBlock = undefined;
          return chunk;
        };

        const buildReplayEnvelope = () => {
          const historyPrefixDigest = computeHistoryPrefixDigest(
            options.messages,
            options.messages.length,
            options.system,
          );
          const meta: AgyReplayMetadata = {
            version: 1,
            dshSessionId: options.sessionId,
            acpSessionId: this.#activeAcpSessionId ?? '',
            rawModelId: targetRawModelId,
            syncedMessageCount: options.messages.length + 1,
            toolsFingerprint: toolsFp,
            historyPrefixDigest,
            ...(this.#cachedPromptBaseline > 0
              ? {
                  cachedPromptBaseline: this.#cachedPromptBaseline,
                  baselineUpdatedAt: Date.now(),
                }
              : {}),
          };
          if (options.purpose === undefined) {
            this.#lastToolsFingerprint = toolsFp;
            this.#lastHistoryPrefixDigest = historyPrefixDigest;
          }
          return { response: meta };
        };

        /** DSH tool-call blocks for calls this step just claimed from the mailbox. */
        const emitToolCallBlocks = async function* (
          calls: readonly PendingMcpToolCall[],
        ): AsyncGenerator<StreamChunk> {
          const closed = closeOpenBlock();
          if (closed) yield closed;
          for (const call of calls) {
            const idx = nextBlockIndex++;
            const callId = ToolCallId(call.toolCallId);
            stepOutputChars += call.toolName.length + call.argumentsJson.length;
            yield { type: 'block-start', index: idx, blockType: 'tool-call' };
            yield {
              type: 'tool-call-delta',
              index: idx,
              id: callId,
              name: call.toolName,
              argumentsDelta: call.argumentsJson,
            };
            yield {
              type: 'block-end',
              index: idx,
              block: {
                type: 'tool-call',
                id: callId,
                name: call.toolName,
                arguments: call.argumentsJson,
              },
            };
          }
        };

        while (true) {
          const step = await queue.next();
          if (step.done) break;
          const ev = step.value;

          if (ev.kind === 'thought') {
            if (!hasVisibleText) pendingLeadingWhitespace = '';
            if (openBlock && openBlock.type !== 'reasoning') {
              yield closeOpenBlock()!;
            }
            if (!openBlock) {
              openBlock = { index: nextBlockIndex++, type: 'reasoning', text: '' };
              yield { type: 'block-start', index: openBlock.index, blockType: 'reasoning' };
            }
            openBlock.text += ev.text;
            stepOutputChars += ev.text.length;
            stepThoughtChars += ev.text.length;
            yield { type: 'reasoning-delta', index: openBlock.index, text: ev.text };
            continue;
          }

          if (ev.kind === 'text') {
            if (!hasVisibleText) {
              if (ev.text.trim().length === 0) {
                pendingLeadingWhitespace += ev.text;
                continue;
              }
              hasVisibleText = true;
            }
            const textChunk =
              pendingLeadingWhitespace.length > 0
                ? pendingLeadingWhitespace + ev.text
                : ev.text;
            pendingLeadingWhitespace = '';
            if (openBlock && openBlock.type !== 'text') {
              yield closeOpenBlock()!;
            }
            if (!openBlock) {
              openBlock = { index: nextBlockIndex++, type: 'text', text: '' };
              yield { type: 'block-start', index: openBlock.index, blockType: 'text' };
            }
            openBlock.text += textChunk;
            stepOutputChars += textChunk.length;
            yield { type: 'text-delta', index: openBlock.index, text: textChunk };
            continue;
          }

          if (ev.kind === 'tool-staged') {
            // Claim everything agy has staged so far. A call that arrived while the previous
            // step was being yielded is still staged here: it joins this step instead of
            // being lost, and only what we yield below becomes "dispatched" to DSH.
            const batch = endpoint.claimStagedCalls();
            if (batch.length === 0) continue;
            yield* emitToolCallBlocks(batch);
            // Stragglers that landed while the blocks above were streaming join the same step.
            for (let late = endpoint.claimStagedCalls(); late.length > 0; late = endpoint.claimStagedCalls()) {
              yield* emitToolCallBlocks(late);
            }
            pendingLeadingWhitespace = '';

            const turnUsage = this.#inFlightTurnUsage;
            if (turnUsage) {
              turnUsage.toolBatchCount += 1;
              const estOutTokens = Math.max(1, Math.ceil(stepOutputChars / 4));
              const fallbackStepUsed =
                (turnUsage.estimatedPrevTotalTokens ?? this.#cachedPromptBaseline) +
                (turnUsage.pendingInputDeltaTokens ?? 1) +
                estOutTokens;
              const hasAuthoritativeUsed =
                turnUsage.pendingStepUsed !== undefined && turnUsage.pendingStepUsed > 0;
              const stepUsed = hasAuthoritativeUsed
                ? turnUsage.pendingStepUsed!
                : fallbackStepUsed;
              turnUsage.pendingStepUsed = undefined;
              turnUsage.finalStepObservedUsed = undefined;
              turnUsage.pendingInputDeltaTokens = 0;

              if (stepUsed > 0) {
                const { usage: stepUsage, nextCachedPromptBaseline, compacted } =
                  estimateIntermediateStepUsage({
                    stepUsedTokens: stepUsed,
                    emittedOutputChars: stepOutputChars,
                    emittedThoughtChars: stepThoughtChars,
                    cachedPromptBaseline: this.#cachedPromptBaseline,
                    authoritative: hasAuthoritativeUsed,
                  });
                if (compacted) {
                  turnUsage.compactionDetected = true;
                }
                this.#cachedPromptBaseline = nextCachedPromptBaseline;
                const stepPromptTokens =
                  stepUsage.inputTokens +
                  (stepUsage.cacheReadTokens ?? 0) +
                  (stepUsage.cacheWriteTokens ?? 0);
                const visibleOutTokens = Math.max(
                  0,
                  stepUsage.outputTokens - (stepUsage.reasoningTokens ?? 0),
                );
                // Reasoning (`thought`) tokens are not re-injected verbatim as raw prompt text
                // on subsequent steps; exclude them so fallback steps never drift upward.
                turnUsage.estimatedPrevTotalTokens = stepPromptTokens + visibleOutTokens;
                turnUsage.lastStepUsed = stepUsed;
                turnUsage.emittedInput += stepUsage.inputTokens;
                turnUsage.emittedOutput += stepUsage.outputTokens;
                turnUsage.emittedCacheRead += stepUsage.cacheReadTokens ?? 0;
                turnUsage.emittedCacheWrite += stepUsage.cacheWriteTokens ?? 0;
                turnUsage.emittedReasoning += stepUsage.reasoningTokens ?? 0;
                turnUsage.emittedSteps += 1;
                if (!hasAuthoritativeUsed) {
                  turnUsage.heuristicEmittedSteps += 1;
                }
                yield { type: 'usage', usage: stepUsage };
              }
            }

            delivered = true;
            yield {
              type: 'finish',
              reason: { kind: 'tool-calls' },
              replayState: buildReplayEnvelope(),
            };
            queue.close();
            break;
          }

          if (ev.kind === 'prompt-done') {
            const turnUsage = this.#inFlightTurnUsage;
            this.#inFlightTurnUsage = undefined;
            this.#inFlightPrompt = undefined;
            const closed = closeOpenBlock();
            if (closed) yield closed;

            const { usage, nextCachedPromptBaseline } = reconcileFinalStepUsage(
              ev.response.usage,
              turnUsage,
            );
            if (usage) {
              this.#cachedPromptBaseline = nextCachedPromptBaseline;
              yield { type: 'usage', usage };
            }

            // Report the terminal outcome exactly as agy produced it. Nothing here retries or
            // hides: an empty reply is DSH's `EMPTY_RESPONSE` (its retry policy decides what
            // happens next), a cancelled turn is `aborted`, anything unknown is an error.
            const stopReason = ev.response.stopReason;
            if (stopReason === 'cancelled') {
              throw new LlmError('Antigravity cancelled the turn', 'ABORTED');
            }
            if (stopReason === 'refusal') {
              throw new LlmError(
                'Antigravity refused to answer this request (stopReason "refusal")',
                'CONTENT_REFUSED',
              );
            }
            if (stopReason !== 'end_turn' && stopReason !== 'max_tokens') {
              throw new LlmError(
                `Antigravity returned an unsupported stopReason "${String(stopReason)}"`,
                'INVALID_RESPONSE',
              );
            }
            if (!hasVisibleText && stopReason === 'end_turn') {
              throw new LlmError(
                'Antigravity finished the turn without any visible text (empty or whitespace-only response)',
                EMPTY_RESPONSE_CODE,
              );
            }

            pendingLeadingWhitespace = '';
            delivered = true;
            yield {
              type: 'finish',
              reason:
                stopReason === 'max_tokens'
                  ? ({ kind: 'max-tokens' } as const)
                  : ({ kind: 'stop' } as const),
              replayState: buildReplayEnvelope(),
            };
            queue.close();
            break;
          }

          if (ev.kind === 'aborted') {
            this.#inFlightTurnUsage = undefined;
            // Preserve #inFlightPrompt so finally -> #abortInFlightTurn() awaits the cancelled
            // session/prompt flush before closing the session and releasing SQLite locks.
            queue.close();
            throw ev.reason;
          }

          if (ev.kind === 'error') {
            this.#inFlightTurnUsage = undefined;
            this.#inFlightPrompt = undefined;
            queue.close();
            throw ev.error;
          }
        }
      } finally {
        options.signal?.removeEventListener('abort', onAbort);
        detachStaged();
        queue.close();
        if (this.#activeAcpSessionId) client.setStreamCallbacks(this.#activeAcpSessionId);
        if (!delivered || options.purpose !== undefined) {
          // One-shot sessions (auxiliary requests, unkeyed requests) end with their turn and are
          // removed from disk right after closing; a host switch may also have left a newer
          // endpoint behind that only this runtime still references.
          const finishedSessionId = this.#activeAcpSessionId;
          this.#endpoint?.dispose();
          endpoint.dispose();
          this.#endpoint = undefined;
          await this.#abortInFlightTurn(true, cancelSent);
          if (finishedSessionId && this.#oneShot) {
            await this.#storageGc.deleteSessionFiles([finishedSessionId]);
          }
        } else {
          // The step handed tool calls to DSH; keep listening for an abort while DSH runs them.
          this.#armGapAbort(options.signal, endpoint);
        }
      }
    } finally {
      this.#busy = false;
      this.#lastUsedAt = Date.now();
      this.#scheduleIdleTimer(cfg.idleTtlMs);
    }
  }

  async dispose(): Promise<void> {
    await this.#pendingGapAbort;
    this.#clearIdleTimer();
    this.#endpoint?.dispose();
    this.#endpoint = undefined;
    this.#inFlightTurnUsage = undefined;
    this.#inFlightPrompt = undefined;
    this.#disarmGapAbort();
    const sessionId = this.#activeAcpSessionId;
    this.#clearActiveSessionState();
    const client = this.#client;
    this.#client = undefined;
    if (sessionId) await client?.closeSession(sessionId);
    if (sessionId && this.#oneShot) await this.#storageGc.deleteSessionFiles([sessionId]);
    this.#transport.unbind(this);
    if (this.#ownsTransport) await this.#transport.dispose();
  }

  async #ensureClient(cfg: ResolvedAgyAcpConfig): Promise<AcpWorkerClient> {
    const mine = this.#client;
    if (mine?.alive && this.#activeAcpSessionId) {
      // A session already running keeps finishing on its host, even once that host is
      // retired (its binary was replaced): only a brand-new ACP session needs a host that
      // can still spawn workers, and that move happens in #createSessionOnUsableHost.
      this.#transport.probeAndRetire(mine);
      return mine;
    }
    const client = await this.#transport.get(cfg);
    if (client !== this.#client) {
      this.#switchClient(client);
    }
    return client;
  }

  /** Drop every piece of state tied to the previous host and bind this runtime to `client`. */
  #switchClient(client: AcpWorkerClient): void {
    const previous = this.#client;
    if (previous === client) return;
    this.#logger.info(
      `ACP session ${this.id} moves from agy host pid=${previous?.pid ?? '-'} to pid=${client.pid}`,
    );
    this.#endpoint?.dispose();
    this.#endpoint = undefined;
    this.#clearActiveSessionState();
    this.#inFlightPrompt = undefined;
    this.#inFlightTurnUsage = undefined;
    this.#client = client;
    this.#transport.bind(this, client);
  }

  /**
   * The session's MCP endpoint, created when missing and always advertising `tools`, so a
   * host switch (which disposes the previous endpoint) can never hand `session/new` an
   * empty tool catalog.
   */
  async #ensureEndpoint(
    cfg: ResolvedAgyAcpConfig,
    tools: readonly ToolSchema[] | undefined,
  ): Promise<McpSessionEndpoint> {
    if (!this.#endpoint) {
      this.#endpoint = await this.#mcpBridge.createSessionEndpoint({
        maxToolOutputBytes: cfg.maxToolOutputBytes,
        batchWindowMs: cfg.batchWindowMs,
      });
      this.#endpoint.onClaimedCallLost = (call, reason) => {
        // agy no longer waits for this call's result. The claimed set shrinks, so the next
        // step's sync plan adapts on its own; the loss is logged, never silently absorbed.
        this.#logger.warn(
          `ACP session ${this.id}: tool call ${call.toolCallId} (${call.toolName}) was claimed by DSH but ${reason}`,
        );
      };
    }
    this.#endpoint.setTools(tools);
    return this.#endpoint;
  }

  async #openFreshSession(
    cfg: ResolvedAgyAcpConfig,
    tools: readonly ToolSchema[] | undefined,
  ): Promise<AcpNewSessionResult> {
    if (this.#activeAcpSessionId) {
      await this.#client!.closeSession(this.#activeAcpSessionId);
      this.#clearActiveSessionState();
    }
    // A host switch disposes the endpoint along with the old session state; always hand
    // `session/new` the endpoint that is current *after* the switch.
    const { created } = await this.#createSessionOnUsableHost(
      cfg,
      async () => this.#ensureEndpoint(cfg, tools),
      true,
    );
    this.#activeAcpSessionId = created.sessionId;
    this.#activeRawModelId = created.currentModelId;
    return created;
  }

  /**
   * `session/new` on a host that can still spawn workers. A stale host is retired before
   * the call; if it still fails with `-32603 fork/exec` the (side-effect-free) call is
   * retried exactly once on a fresh host. `session/prompt` is never retried.
   */
  async #createSessionOnUsableHost(
    cfg: ResolvedAgyAcpConfig,
    endpoint: () => Promise<McpSessionEndpoint | undefined>,
    rebind: boolean,
  ): Promise<{ client: AcpWorkerClient; created: AcpNewSessionResult }> {
    let client = this.#client!;
    if (this.#transport.probeAndRetire(client)) {
      client = await this.#transport.get(cfg);
      if (rebind) this.#switchClient(client);
    }
    try {
      return { client, created: await client.createSession({ endpoint: await endpoint(), cwd: cfg.workingDirectory }) };
    } catch (error) {
      if (!isStaleHostSpawnError(error)) throw error;
      this.#transport.retire(
        client,
        `session/new failed: ${redactSensitive(error instanceof Error ? error.message : String(error))}`,
      );
      const fresh = await this.#transport.get(cfg);
      if (rebind) this.#switchClient(fresh);
      this.#logger.warn(
        `ACP session ${this.id}: retried session/new once on fresh agy host pid=${fresh.pid} after -32603 fork/exec`,
      );
      return { client: fresh, created: await fresh.createSession({ endpoint: await endpoint(), cwd: cfg.workingDirectory }) };
    }
  }

  async #ensureCatalog(cfg: ResolvedAgyAcpConfig): Promise<void> {
    if (this.#catalog.snapshot?.rawModels.length) return;
    const { client, created: probe } = await this.#createSessionOnUsableHost(
      cfg,
      async () => undefined,
      false,
    );
    try {
      if (probe.availableModels.length) this.#catalog.update(probe.availableModels, probe.tier);
    } finally {
      await client.closeSession(probe.sessionId);
      await this.#storageGc.deleteSessionFiles([probe.sessionId]);
    }
  }

  async #selectModel(
    client: AcpWorkerClient,
    options: Pick<GenerateOptions<string>, 'model' | 'reasoningEffort'>,
    cfg: ResolvedAgyAcpConfig,
    fresh?: AcpNewSessionResult,
  ): Promise<string> {
    const sessionId = this.#activeAcpSessionId;
    if (!sessionId) throw new Error('Cannot select a model without an active ACP session');
    // Fresh data overrides the shared cache, even if empty. Never probe twice.
    if (fresh) this.#catalog.update(fresh.availableModels, fresh.tier);
    else await this.#ensureCatalog(cfg);
    const snapshot = this.#catalog.snapshot;
    if (!snapshot?.rawModels.length) {
      throw new Error('dsh-agy-native: agy returned an empty model catalog; cannot verify the requested model.');
    }
    const targetRawModelId = this.#catalog.resolveRawModelId(options.model, options.reasoningEffort);
    if (!snapshot.rawModels.some((m) => m.modelId === targetRawModelId)) {
      throw new Error(
        `dsh-agy-native: model '${targetRawModelId}' is not available on this Google subscription (${snapshot.tier?.name ?? 'unknown tier'}). Available: ${snapshot.rawModels.map((m) => m.modelId).join(', ')}`,
      );
    }
    if (this.#activeRawModelId !== targetRawModelId) {
      await client.setModel(sessionId, targetRawModelId);
    }
    this.#activeRawModelId = targetRawModelId;
    return targetRawModelId;
  }

  async #abortInFlightTurn(closeExistingSession: boolean, cancelAlreadySent = false): Promise<void> {
    // Snapshot what this call is tearing down: by the time the prompt settles a newer turn
    // may own the runtime, and its session must not be closed or cleared.
    const targetSessionId = this.#activeAcpSessionId;
    const targetClient = this.#client;
    const targetEndpoint = this.#endpoint;
    let settledInTime = true;
    const inFlight = this.#inFlightPrompt;
    if (inFlight && targetSessionId && targetClient?.alive) {
      settledInTime = false;
      // Signal session/cancel BEFORE rejecting suspended MCP calls so `agy` exits with
      // `stopReason: 'cancelled'` instead of triggering an extra LLM retry round-trip.
      if (!cancelAlreadySent) {
        this.#logger.info(`ACP session ${this.id}: cancelling in-flight turn (session/cancel)`);
        targetClient.cancelPrompt(targetSessionId);
      }
      targetEndpoint?.cancelAllPending('Turn superseded');
      await Promise.race([
        inFlight.then(
          () => {
            settledInTime = true;
          },
          () => {
            settledInTime = true;
          },
        ),
        new Promise<void>((r) => {
          const timer = setTimeout(r, 5_000);
          timer.unref?.();
        }),
      ]);
      if (!settledInTime) {
        this.#logger.warn(`ACP session ${this.id}: prompt did not settle within 5s of session/cancel; closing it anyway`);
      }
    } else {
      targetEndpoint?.cancelAllPending('Turn superseded');
    }
    if (this.#activeAcpSessionId !== targetSessionId || this.#client !== targetClient) return;
    this.#inFlightTurnUsage = undefined;
    this.#inFlightPrompt = undefined;
    if (closeExistingSession || !settledInTime) {
      if (targetSessionId && targetClient?.alive) {
        await targetClient.closeSession(targetSessionId);
      }
      this.#clearActiveSessionState();
      this.#disarmGapAbort();
    }
  }

  /**
   * Keep watching `signal` while DSH executes the tool calls a step just yielded. An abort
   * in that gap must still reach the suspended ACP turn; nothing else would ever deliver it.
   */
  #armGapAbort(signal: AbortSignal | undefined, endpoint: McpSessionEndpoint): void {
    if (!signal || signal.aborted || endpoint.claimedCount === 0) return;
    const listener = () => {
      this.#gapAbort = undefined;
      const reason =
        signal.reason instanceof Error ? signal.reason : new Error(String(signal.reason ?? 'Request aborted'));
      this.#logger.info(
        `ACP session ${this.id}: abort arrived while DSH was executing tool calls (${reason.message}); cancelling the suspended turn`,
      );
      const teardown = this.#abortInFlightTurn(true)
        .then(() => {
          if (this.#endpoint === endpoint) {
            endpoint.dispose();
            this.#endpoint = undefined;
          }
        })
        .catch((error: unknown) => {
          this.#logger.warn(
            `ACP session ${this.id}: gap-abort teardown failed: ${redactSensitive(error instanceof Error ? error.message : String(error))}`,
          );
        });
      this.#pendingGapAbort = teardown;
      void teardown.then(() => {
        if (this.#pendingGapAbort === teardown) this.#pendingGapAbort = undefined;
      });
    };
    this.#gapAbort = { signal, listener };
    signal.addEventListener('abort', listener, { once: true });
  }

  #disarmGapAbort(): void {
    const armed = this.#gapAbort;
    if (!armed) return;
    this.#gapAbort = undefined;
    armed.signal.removeEventListener('abort', armed.listener);
  }

  #clearActiveSessionState(): void {
    this.#activeAcpSessionId = undefined;
    this.#activeRawModelId = undefined;
    this.#lastToolsFingerprint = undefined;
    this.#lastHistoryPrefixDigest = undefined;
    this.#cachedPromptBaseline = 0;
  }

  #attachPromptCompletion(
    promptPromise: Promise<AcpPromptResponse>,
    queue: AsyncEventQueue<TurnQueueEvent>,
  ): void {
    promptPromise.then(
      (response) => {
        queue.push({ kind: 'prompt-done', response });
      },
      (err: unknown) => {
        const error = err instanceof Error ? err : new Error(String(err));
        queue.push({ kind: 'error', error });
      },
    );
  }

  #scheduleIdleTimer(idleTtlMs: number): void {
    this.#clearIdleTimer();
    if (idleTtlMs <= 0) return;
    this.#idleTimer = setTimeout(() => {
      if (this.#busy) {
        this.#scheduleIdleTimer(idleTtlMs);
        return;
      }
      if (this.hasPendingToolTurn && !this.#pendingIdleSkipped) {
        // DSH is still executing the tool calls we handed it: grant one full extra idle
        // period, after which a turn whose results never came back counts as abandoned.
        this.#pendingIdleSkipped = true;
        this.#scheduleIdleTimer(idleTtlMs);
        return;
      }
      if (this.hasPendingToolTurn) {
        this.#logger.warn(
          `ACP session ${this.id}: tool results never arrived within ${idleTtlMs * 2}ms; reclaiming the suspended turn`,
        );
      }
      // Close the ACP session while its host is still up; only then report the slot idle.
      void this.dispose().then(
        () => {
          if (!this.#busy) this.#onIdle?.();
        },
        (error: unknown) => {
          this.#logger.warn(
            `ACP session ${this.id}: idle disposal failed: ${redactSensitive(error instanceof Error ? error.message : String(error))}`,
          );
        },
      );
    }, idleTtlMs);
    this.#idleTimer.unref?.();
  }

  #clearIdleTimer(): void {
    if (this.#idleTimer) {
      clearTimeout(this.#idleTimer);
      this.#idleTimer = undefined;
    }
  }
}

interface AgyPoolOptions {
  getConfig: () => ResolvedAgyAcpConfig;
  mcpBridge: LoopbackMcpBridge;
  catalog: AgyModelCatalog;
  loadImage?: ImageBytesLoader;
  logger?: AgyLogger;
  /** Replace the host-staleness probe so tests can simulate a replaced binary. */
  hostStaleReasonProbe?: HostStaleReasonProbe;
  /**
   * Grace period before the shared host is closed once no session remains
   * (default 15s; 0 closes immediately). Keeps back-to-back requests from thrashing.
   */
  transportIdleGraceMs?: number;
}

const DEFAULT_TRANSPORT_IDLE_GRACE_MS = 15_000;

/** Multiplex independent DSH conversations over one long-lived ACP connection. */
export class AgyWorkerPool {
  readonly #sessions = new Map<string | symbol, SessionRuntime>();
  readonly #locks = new Map<SessionRuntime, Promise<void>>();
  readonly #opts: AgyPoolOptions;
  #probe?: Promise<void>;
  #transport: SharedTransport;
  #transportIdleTimer?: NodeJS.Timeout;
  readonly #logger: AgyLogger;
  readonly #transportIdleGraceMs: number;
  readonly #storageGc: AgyStorageGc;

  constructor(opts: AgyPoolOptions) {
    this.#logger = opts.logger ?? noopLogger;
    this.#transportIdleGraceMs = opts.transportIdleGraceMs ?? DEFAULT_TRANSPORT_IDLE_GRACE_MS;
    const cfg = opts.getConfig();
    this.#storageGc = new AgyStorageGc({
      stateDir: resolveAgyStateDir({ geminiDir: cfg.geminiDir }),
      getRetentionDays: () => this.#opts.getConfig().sessionRetentionDays,
      logger: this.#logger,
    });
    this.#opts = opts;
    this.#transport = this.#makeTransport();
  }

  /** Age-based backstop over the isolated data directory; never touches a live ACP session. */
  sweepAgedStorage(): Promise<GcSummary> {
    const active = new Set<string>();
    for (const slot of this.#sessions.values()) {
      const id = slot.activeAcpSessionId;
      if (id) active.add(id);
    }
    return this.#storageGc.sweepAged(active);
  }

  async ensureCatalogLoaded(): Promise<void> {
    if (this.#opts.catalog.snapshot?.rawModels.length) return;
    // The idle-exit check must see `#probe` cleared, so schedule it only after that.
    return this.#probe ??= this.#probeCatalog().finally(() => {
      this.#probe = undefined;
      this.#scheduleTransportIdleExit();
    });
  }

  #makeTransport(): SharedTransport {
    return new SharedTransport({ logger: this.#logger, staleProbe: this.#opts.hostStaleReasonProbe });
  }

  async #probeCatalog(): Promise<void> {
    this.#clearTransportIdleTimer();
    const probe = new SessionRuntime({ ...this.#opts, storageGc: this.#storageGc, transport: this.#transport, id: 'catalog' });
    try {
      await probe.probeCatalog();
    } finally {
      await probe.dispose();
    }
  }

  /**
   * Close the shared host once no session is left, after a short grace period. Sessions
   * own their idle lifetime; the host itself is worthless without them.
   */
  #scheduleTransportIdleExit(): void {
    if (this.#transportIdleTimer || this.#sessions.size > 0 || this.#probe) return;
    this.#transportIdleTimer = setTimeout(() => {
      this.#transportIdleTimer = undefined;
      if (this.#sessions.size > 0 || this.#probe) return;
      const idle = this.#transport;
      this.#transport = this.#makeTransport();
      this.#logger.info(`no ACP session left; closing the idle agy host after ${this.#transportIdleGraceMs}ms`);
      void idle.dispose()
        .then(async () => {
          // The sweep feeds the summaries check, so it has to finish first.
          await this.sweepAgedStorage();
          // A request may already have started the next host while this one was shutting down;
          // its summaries index is live and must stay.
          if (this.#sessions.size > 0 || this.#probe || this.#transport.hasHost) return;
          await this.#storageGc.deleteSummariesIfStale();
        }, (error: unknown) => {
        this.#logger.warn(
          `idle agy host disposal failed: ${redactSensitive(error instanceof Error ? error.message : String(error))}`,
        );
      });
    }, this.#transportIdleGraceMs);
    this.#transportIdleTimer.unref?.();
  }

  #clearTransportIdleTimer(): void {
    if (this.#transportIdleTimer) {
      clearTimeout(this.#transportIdleTimer);
      this.#transportIdleTimer = undefined;
    }
  }

  /** Wait for the slot's previous turn, but leave the queue at once when `signal` aborts. */
  #awaitTurnOrAbort(previous: Promise<void> | undefined, signal: AbortSignal | undefined): Promise<void> {
    if (!previous) {
      signal?.throwIfAborted();
      return Promise.resolve();
    }
    if (!signal) return previous;
    return new Promise<void>((resolve, reject) => {
      const onAbort = () => {
        signal.removeEventListener('abort', onAbort);
        reject(
          new LlmError(
            `Antigravity turn aborted while queued behind another turn: ${String(signal.reason ?? 'aborted')}`,
            'ABORTED',
          ),
        );
      };
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener('abort', onAbort, { once: true });
      previous.then(
        () => {
          signal.removeEventListener('abort', onAbort);
          resolve();
        },
        (error: unknown) => {
          signal.removeEventListener('abort', onAbort);
          reject(error);
        },
      );
    });
  }

  async *stream(options: GenerateOptions<string>): AsyncGenerator<StreamChunk> {
    if (options.signal?.aborted) {
      throw options.signal.reason instanceof Error
        ? options.signal.reason
        : new LlmError('Antigravity turn aborted before start', 'ABORTED');
    }
    // Only conversation turns own a conversation slot; every auxiliary request (compaction,
    // ephemeral, titles, ...) gets its own one-shot slot so it can never touch the main line.
    const usesConversationSession = Boolean(options.sessionId) && options.purpose === undefined;
    let key: string | symbol = usesConversationSession
      ? String(options.sessionId)
      : Symbol('request');
    // Unkeyed tool continuations can rejoin only another unkeyed request.
    if (typeof key === 'symbol' && options.purpose === undefined) {
      for (let i = options.messages.length - 1; i >= 0; i--) {
        const replay = extractReplayMetadata(options.messages[i]!);
        if (!replay) continue;
        for (const [candidate, runtime] of this.#sessions) {
          if (typeof candidate === 'symbol' && runtime.activeAcpSessionId === replay.acpSessionId) key = candidate;
        }
        break;
      }
    }
    let slot = this.#sessions.get(key);
    if (!slot) {
      this.#clearTransportIdleTimer();
      slot = new SessionRuntime({
        ...this.#opts,
        storageGc: this.#storageGc,
        transport: this.#transport,
        id: String(key),
        oneShot: typeof key === 'symbol',
        onIdle: () => {
          this.#sessions.delete(key);
          this.#scheduleTransportIdleExit();
        },
      });
      this.#sessions.set(key, slot);
    }
    const previous = this.#locks.get(slot);
    let release!: () => void;
    const lock = new Promise<void>(resolve => { release = resolve; });
    this.#locks.set(slot, lock);
    try {
      await this.#awaitTurnOrAbort(previous, options.signal);
    } catch (error) {
      // Leave the queue intact: a request waiting on `lock` must still wait for the turn
      // `previous` guards. Only once that turn ends does the chain move on.
      if (previous) {
        void previous.finally(() => {
          release();
          if (this.#locks.get(slot) === lock) this.#locks.delete(slot);
        });
      } else {
        release();
        if (this.#locks.get(slot) === lock) this.#locks.delete(slot);
      }
      throw error;
    }
    try {
      yield* slot.streamTurn(options);
    } finally {
      release();
      if (this.#locks.get(slot) === lock) {
        this.#locks.delete(slot);
        if (typeof key === 'symbol' && !slot.hasPendingToolTurn) {
          this.#sessions.delete(key);
          await slot.dispose();
          this.#scheduleTransportIdleExit();
        }
      }
    }
  }

  async dispose(): Promise<void> {
    this.#clearTransportIdleTimer();
    await Promise.allSettled([...this.#sessions.values()].map(slot => slot.dispose()));
    this.#sessions.clear();
    await this.#transport.dispose();
    // The host can restart this adapter instance after disposal. Reopen lazily on first use.
    this.#transport = this.#makeTransport();
  }
}

// Preserve the public constructor exported by ./core.
export { SessionRuntime as AgyWorkerSlot };
