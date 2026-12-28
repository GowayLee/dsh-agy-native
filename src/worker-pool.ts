import { LlmError } from '@deepseek-ai/dsh-llm';
import type { GenerateOptions, StreamChunk } from '@deepseek-ai/dsh-llm';
import { resolveAgyStateDir } from './agy-paths.js';
import type { AgyModelCatalog } from './catalog.js';
import { type AgyLogger, errorMessage, noopLogger, redactSensitive } from './logging.js';
import type { LoopbackMcpBridge } from './mcp-bridge.js';
import { extractReplayMetadata } from './session-plan.js';
import { SessionRuntime } from './session-runtime.js';
import { SessionDigestIndex } from './session-digests.js';
import type { ImageBytesLoader } from './session-sync.js';
import { type HostStaleReasonProbe, SharedTransport } from './shared-transport.js';
import { AgyStorageGc, type GcSummary } from './storage-gc.js';
import type { ResolvedAgyAcpConfig } from './types.js';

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
  /** Persisted `acpSessionId -> digest` index (`dshHomePath('state', …)`); in memory only when absent. */
  digestIndexPath?: string;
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
  readonly #digests: SessionDigestIndex;

  constructor(opts: AgyPoolOptions) {
    this.#logger = opts.logger ?? noopLogger;
    this.#transportIdleGraceMs = opts.transportIdleGraceMs ?? DEFAULT_TRANSPORT_IDLE_GRACE_MS;
    const cfg = opts.getConfig();
    this.#digests = new SessionDigestIndex({ filePath: opts.digestIndexPath, logger: this.#logger });
    this.#storageGc = new AgyStorageGc({
      stateDir: resolveAgyStateDir({ geminiDir: cfg.geminiDir }),
      getRetentionDays: () => this.#opts.getConfig().sessionRetentionDays,
      logger: this.#logger,
      onSessionsRemoved: (ids) => this.#digests.delete(ids),
    });
    this.#opts = opts;
    this.#transport = this.#makeTransport();
  }

  /**
   * Age-based backstop over the isolated data directory; never touches a live ACP session nor
   * one in `extraActive` (sessions a request is about to resume).
   */
  sweepAgedStorage(extraActive: Iterable<string> = []): Promise<GcSummary> {
    const active = new Set<string>(extraActive);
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
    const probe = new SessionRuntime({ ...this.#opts, storageGc: this.#storageGc, digests: this.#digests, transport: this.#transport, id: 'catalog' });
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
          if (this.#sessions.size > 0 || this.#probe || this.#transport.hasHost) {
            this.#logger.info('idle agy host closed; summaries index kept for the session or host now running');
            return;
          }
          await this.#storageGc.deleteSummariesIfStale();
        }, (error: unknown) => {
        this.#logger.warn(
          `idle agy host disposal failed: ${redactSensitive(errorMessage(error))}`,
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
          if (typeof candidate === 'symbol' && runtime.activeAcpSessionId === replay.acpSessionId) {
            key = candidate;
            break;
          }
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
        digests: this.#digests,
        transport: this.#transport,
        id: String(key),
        oneShot: typeof key === 'symbol',
        onEvict: () => {
          if (this.#sessions.get(key) === slot) this.#sessions.delete(key);
        },
        onIdle: () => this.#scheduleTransportIdleExit(),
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
