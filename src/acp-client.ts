import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  HarnessError,
  INVALID_CREDENTIAL_CODE,
  QUOTA_EXCEEDED_CODE,
} from '@deepseek-ai/dsh-llm';
import { createSanitizedAgyEnv, hostExeMismatch } from './binary.js';
import { errorMessage, redactSensitive, summarizeStderr } from './logging.js';
import { MCP_SERVER_NAME, type McpSessionEndpoint } from './mcp-bridge.js';
import { VERSION } from './version.js';
import type {
  AcpAvailableModel,
  AcpPromptPart,
  AcpPromptResponse,
  AcpSubscriptionTier,
  AcpUsageUpdate,
} from './types.js';

const MAX_NDJSON_LINE_BYTES = 32 * 1024 * 1024; // 32 MiB (avoids 256 KiB model-catalog overflow)
const MAX_STDERR_TAIL_CHARS = 4096;
/** Best-effort teardown must not wait out a whole request timeout on a hung close. */
const CLOSE_SESSION_TIMEOUT_MS = 3000;
/** SIGKILL grace after SIGTERM. */
const SIGKILL_GRACE_MS = 1500;
/** An orphaned `--process-per-session` worker that inherited stdout would never deliver 'end'. */
const EXIT_DRAIN_CAP_MS = 2000;

/**
 * Matches in-band upstream API failure banners emitted by `agy`'s internal `run.go` retry loop,
 * e.g. `⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429): Resource has been exhausted...`
 */
const IN_BAND_API_ERROR_RE =
  /^\s*⚠\s*(?:API error \(attempt \d+\):\s*)?((?:RESOURCE_EXHAUSTED|PERMISSION_DENIED|TOS_VIOLATION|UNAUTHENTICATED|INVALID_ARGUMENT)\s*\(code \d+\):[^\n]*)/i;

/**
 * Matches standalone in-band transient stream-interruption banners emitted by `agy`'s internal
 * recovery loop (`ERROR_MESSAGE` step) before it auto-continues the turn.
 */
const IN_BAND_STREAM_INTERRUPTED_RE =
  /^\s*⚠\s*The stream was interrupted\.\s*Please continue the task you were working on\.\s*$/i;

export function isInBandStreamInterruptedNotice(chunkText: string): boolean {
  return IN_BAND_STREAM_INTERRUPTED_RE.test(chunkText);
}

export function classifyInBandAgyApiError(chunkText: string): HarnessError | undefined {
  const match = IN_BAND_API_ERROR_RE.exec(chunkText);
  if (!match) return undefined;
  const detail = match[1]!.trim();
  const upper = detail.toUpperCase();
  if (upper.includes('UNAUTHENTICATED')) {
    return new HarnessError(
      `Antigravity upstream authentication error: ${detail} (run 'agy login' to refresh credentials)`,
      INVALID_CREDENTIAL_CODE,
    );
  }
  if (
    upper.includes('RESOURCE_EXHAUSTED') ||
    upper.includes('TOS_VIOLATION') ||
    upper.includes('PERMISSION_DENIED')
  ) {
    return new HarnessError(
      `Antigravity upstream quota/policy rejection (circuit breaker tripped on attempt 1 to prevent retry storm): ${detail}`,
      QUOTA_EXCEEDED_CODE,
    );
  }
  return new HarnessError(`Antigravity upstream API error: ${detail}`, 'INVALID_ARGS');
}

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (reason?: unknown) => void;
}

function createDeferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

/** A JSON-RPC error response from `agy`; `code` is the wire code (`-32603`, `-32000`, …). */
export class AcpRpcError extends Error {
  readonly code: number;
  readonly data?: unknown;

  constructor(code: number, message: string, data?: unknown) {
    super(message);
    this.code = code;
    this.data = data;
  }
}

/**
 * Whether a `session/new` rejection means the host could not fork/exec a worker (stale or
 * missing host binary). Only this -32603 flavour is worth one retry on a fresh host;
 * configuration failures such as `language server failed to start` are not.
 */
export function isStaleHostSpawnError(error: unknown): boolean {
  return error instanceof AcpRpcError && error.code === -32603 && /fork\/exec|starting worker/i.test(error.message);
}

/** A request as handed to agy: its wire id and the promise of its response. */
interface SentRpc<T> {
  id: number;
  promise: Promise<T>;
}

export interface AcpAgentCapabilitiesSummary {
  protocolVersion: number;
  image: boolean;
  loadSession: boolean;
  /** `session/resume` is available: zero-replay recovery that still accepts `mcpServers`. */
  resumeSession: boolean;
  systemPromptAppend: boolean;
}

export interface AcpNewSessionResult {
  sessionId: string;
  currentModelId?: string;
  availableModels: AcpAvailableModel[];
  tier?: AcpSubscriptionTier;
}

export interface AcpStreamCallbacks {
  onThoughtDelta?: (text: string) => void;
  onTextDelta?: (text: string) => void;
  onUsageUpdate?: (update: AcpUsageUpdate) => void;
}

interface JsonRpcWireMessage {
  jsonrpc?: string;
  id?: number | string;
  method?: string;
  params?: Record<string, unknown>;
  result?: unknown;
  /** JSON-RPC 2.0 requires both `code` and `message` on an error object. */
  error?: { code: number; message: string; data?: unknown };
}

/** The `initialize` fields this adapter reads; everything else agy reports is ignored. */
interface InitializeResult {
  protocolVersion?: number;
  agentInfo?: { version?: string };
  agentCapabilities?: {
    loadSession?: boolean;
    promptCapabilities?: { image?: boolean };
    sessionCapabilities?: { load?: unknown; resume?: unknown };
    _meta?: { antigravity?: { systemPrompt?: { append?: boolean } } };
  };
}

/** Wire shape of `session/new`; `AcpNewSessionResult` is the flattened form callers consume. */
interface SessionNewWireResult {
  sessionId: string;
  models?: {
    currentModelId?: string;
    availableModels?: AcpAvailableModel[];
  };
  _meta?: {
    antigravity?: {
      tier?: AcpSubscriptionTier;
    };
  };
}

/**
 * Persistent JSON-RPC 2.0 client over one official `agy acp --stdio` child process.
 */
export class AcpWorkerClient {
  readonly #agyPath: string;
  readonly #cwd: string;
  readonly #startupTimeoutMs: number;
  readonly #extraArgs: readonly string[];

  #proc?: ChildProcessWithoutNullStreams;
  #tempCwd?: string;
  #rpcId = 0;
  readonly #pendingRpcs = new Map<number | string, Deferred<unknown>>();
  #stderrTail = '';
  #closed = false;
  #closeError?: Error;
  #capabilities?: AcpAgentCapabilitiesSummary;
  #agentVersion?: string;
  #onFatalClose?: (error: Error, client: AcpWorkerClient) => void;

  readonly #sessions = new Map<string, {
    endpoint?: McpSessionEndpoint;
    callbacks?: AcpStreamCallbacks;
    promptId?: number;
  }>();
  #starting?: Promise<AcpAgentCapabilitiesSummary>;

  constructor(opts: {
    agyPath: string;
    cwd?: string;
    startupTimeoutMs: number;
    extraArgs?: readonly string[];
    /** Plugin-owned data root (`--gemini-dir`); `agy` then never writes under `~/.gemini`. */
    geminiDir?: string;
  }) {
    this.#agyPath = opts.agyPath;
    if (opts.cwd) {
      this.#cwd = opts.cwd;
      // Recreated on demand, so deleting the plugin cache never breaks the next spawn.
      fs.mkdirSync(this.#cwd, { recursive: true });
    } else {
      this.#tempCwd = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-agy-native-'));
      this.#cwd = this.#tempCwd;
    }
    this.#startupTimeoutMs = opts.startupTimeoutMs;
    this.#extraArgs = [
      ...(opts.geminiDir ? ['--gemini-dir', path.resolve(opts.geminiDir)] : []),
      ...(opts.extraArgs ?? []),
    ];
  }

  get alive(): boolean {
    return !this.#closed && this.#proc !== undefined && this.#proc.exitCode === null;
  }

  /** Operating-system pid of the `agy acp` host, once spawned. */
  get pid(): number | undefined {
    return this.#proc?.pid;
  }

  /** `agentInfo.version` reported by `initialize` (e.g. `1.6.4`). */
  get agentVersion(): string | undefined {
    return this.#agentVersion;
  }

  /** Observe process-level fatal closes (crash, spawn failure) in addition to RPC rejection. */
  set onFatalClose(listener: ((error: Error, client: AcpWorkerClient) => void) | undefined) {
    this.#onFatalClose = listener;
  }

  /**
   * Why this host can no longer serve *new* per-session workers, or `undefined` while it
   * can. Distinct from `alive`: a host whose binary was replaced on disk keeps running
   * for its existing sessions but fails every `session/new` with `-32603 fork/exec`.
   */
  get hostStaleReason(): string | undefined {
    if (!this.alive || this.#proc?.pid === undefined) return 'host process is not running';
    return hostExeMismatch({ pid: this.#proc.pid, agyPath: this.#agyPath });
  }


  get capabilities(): AcpAgentCapabilitiesSummary | undefined {
    return this.#capabilities;
  }

  get cwd(): string {
    return this.#cwd;
  }

  async start(): Promise<AcpAgentCapabilitiesSummary> {
    if (this.#capabilities && this.alive) return this.#capabilities;
    // Set on 'exit' before the fatal close, so a host still draining its stdout is never re-spawned under this client.
    if (this.#closeError) throw this.#closeError;
    return this.#starting ??= this.#initialize();
  }

  async #initialize(): Promise<AcpAgentCapabilitiesSummary> {
    const args = ['acp', '--stdio', ...this.#extraArgs];
    const proc = spawn(this.#agyPath, args, {
      cwd: this.#cwd,
      env: createSanitizedAgyEnv(),
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    this.#proc = proc;

    proc.stderr.setEncoding('utf8');
    proc.stderr.on('data', (chunk: string) => {
      this.#stderrTail = (this.#stderrTail + chunk).slice(-MAX_STDERR_TAIL_CHARS);
    });

    proc.on('error', (err) => {
      this.#handleFatalClose(new Error(`Failed to spawn agy (${this.#agyPath}): ${err.message}`));
    });

    proc.on('exit', (code, signal) => {
      if (this.#closed) return;
      const error = new Error(
        `Antigravity CLI exited unexpectedly (code=${String(code)}, signal=${String(signal)})${this.#stderrSuffix()}`,
      );
      // 'exit' precedes stdout EOF: let the 'end' flush dispatch agy's last frame before pending RPCs get this generic reason.
      this.#closeError = error;
      const close = () => this.#handleFatalClose(error);
      if (proc.stdout.readableEnded) {
        close();
        return;
      }
      const cap = setTimeout(close, EXIT_DRAIN_CAP_MS);
      cap.unref();
      proc.stdout.once('end', () => {
        clearTimeout(cap);
        close();
      });
    });

    proc.stdin.on('error', (err) => {
      this.#handleFatalClose(new Error(`Antigravity stdin error: ${err.message}`));
    });

    this.#attachStdoutReader(proc);

    const initResult = await this.#rpc<InitializeResult>(
      'initialize',
      {
        protocolVersion: 1,
        clientInfo: { name: 'dsh-agy-native', version: VERSION },
        clientCapabilities: {},
      },
      this.#startupTimeoutMs,
    ).promise;
    this.#agentVersion = initResult.agentInfo?.version;

    const caps = initResult.agentCapabilities ?? {};
    this.#capabilities = {
      protocolVersion: initResult.protocolVersion ?? 1,
      image: Boolean(caps.promptCapabilities?.image),
      loadSession: Boolean(caps.loadSession || caps.sessionCapabilities?.load),
      resumeSession: Boolean(caps.sessionCapabilities?.resume),
      systemPromptAppend: Boolean(caps._meta?.antigravity?.systemPrompt?.append),
    };
    return this.#capabilities;
  }

  /**
   * Create a new ACP session while preserving Antigravity's official `systemInstruction`
   * 100% untouched (never sets `excludeDefaultComponents: true` or `systemPrompt.append`,
   * avoiding Cloud Code Assist `systemInstruction` WAF false-positive 429s).
   */
  async createSession(opts: {
    endpoint?: McpSessionEndpoint;
    cwd?: string;
  }): Promise<AcpNewSessionResult> {
    await this.start();

    const res = await this.#rpc<SessionNewWireResult>(
      'session/new',
      this.#sessionInitParams(opts.endpoint, opts.cwd),
      this.#startupTimeoutMs,
    ).promise;

    this.#sessions.set(res.sessionId, { endpoint: opts.endpoint });
    return {
      sessionId: res.sessionId,
      currentModelId: res.models?.currentModelId,
      availableModels: res.models?.availableModels ?? [],
      tier: res._meta?.antigravity?.tier,
    };
  }

  /**
   * Re-attach a persisted ACP session through `session/resume`: no history replay, and the
   * `mcpServers` passed here are the ones honoured afterwards (verified against agy 1.6.4).
   * The model must be re-selected afterwards (`session/resume` resets config options).
   */
  resumeSession(opts: {
    sessionId: string;
    endpoint?: McpSessionEndpoint;
    cwd?: string;
  }): Promise<void> {
    return this.#attachPersistedSession('session/resume', opts);
  }

  /**
   * Load a persisted ACP session through `session/load` (replays historical updates): the
   * fallback when the host cannot `resume`, and the only way to open a trajectory this plugin
   * has just rewritten into the session's SQLite database.
   */
  async loadSession(opts: {
    sessionId: string;
    endpoint?: McpSessionEndpoint;
    cwd?: string;
  }): Promise<void> {
    return this.#attachPersistedSession('session/load', opts);
  }

  async #attachPersistedSession(
    method: 'session/resume' | 'session/load',
    opts: { sessionId: string; endpoint?: McpSessionEndpoint; cwd?: string },
  ): Promise<void> {
    await this.start();
    if (this.#sessions.has(opts.sessionId)) throw new Error('ACP session is already attached');
    this.#sessions.set(opts.sessionId, { endpoint: opts.endpoint });
    try {
      await this.#rpc(
        method,
        { sessionId: opts.sessionId, ...this.#sessionInitParams(opts.endpoint, opts.cwd) },
        this.#startupTimeoutMs,
      ).promise;
    } catch (error) {
      this.#sessions.delete(opts.sessionId);
      throw error;
    }
  }

  /** `session/new`, `session/resume` and `session/load` all take the same cwd and MCP wiring. */
  #sessionInitParams(endpoint: McpSessionEndpoint | undefined, cwd: string | undefined): Record<string, unknown> {
    return {
      cwd: cwd ?? this.#cwd,
      mcpServers: endpoint?.hasTools ? [endpoint.toAcpMcpServerConfig()] : [],
      _meta: {
        antigravity: {
          enabledTools: [],
          eagerMcpServers: endpoint?.hasTools ? [MCP_SERVER_NAME] : [],
        },
      },
    };
  }

  async setModel(sessionId: string, rawModelId: string): Promise<void> {
    await this.#rpc('session/set_model', { sessionId, modelId: rawModelId }, this.#startupTimeoutMs).promise;
  }

  setStreamCallbacks(sessionId: string, callbacks?: AcpStreamCallbacks): void {
    const session = this.#sessions.get(sessionId);
    if (session) session.callbacks = callbacks;
  }

  /**
   * Start `session/prompt` and return its completion promise. Note that when `agy` invokes
   * an MCP tool on this session’s endpoint, this promise remains pending until all MCP tool calls
   * in the turn have resolved and `agy` finishes its final response (or is cancelled).
   */
  async prompt(
    sessionId: string,
    parts: readonly AcpPromptPart[],
    timeoutMs?: number,
  ): Promise<AcpPromptResponse> {
    const session = this.#sessions.get(sessionId);
    if (!session) throw new Error('ACP session is not attached');
    const { id, promise } = this.#rpc<AcpPromptResponse>(
      'session/prompt',
      { sessionId, prompt: parts },
      timeoutMs,
    );
    session.promptId = id;
    return promise.finally(() => {
      if (session.promptId === id) {
        session.promptId = undefined;
      }
    });
  }

  /** Request graceful cancellation of an in-flight `session/prompt` turn. */
  cancelPrompt(sessionId: string): void {
    if (!this.alive) return;
    this.#writeJsonRpc({
      method: 'session/cancel',
      params: { sessionId },
    });
  }

  async closeSession(sessionId: string): Promise<void> {
    this.#sessions.delete(sessionId);
    if (!this.alive) return;
    try {
      await this.#rpc('session/close', { sessionId }, CLOSE_SESSION_TIMEOUT_MS).promise;
    } catch {
      // Best-effort session cleanup
    }
  }

  async dispose(): Promise<void> {
    // A deliberate shutdown closes every pending RPC the same way, but it is not an event
    // worth logging: only unexpected exits reach `onFatalClose`.
    this.#handleFatalClose(new Error('dsh-agy-native: worker disposed'), false);
    const proc = this.#proc;
    this.#proc = undefined;
    if (proc && proc.exitCode === null) {
      proc.kill('SIGTERM');
      await new Promise<void>((resolve) => {
        const grace = setTimeout(() => {
          if (proc.exitCode === null) proc.kill('SIGKILL');
          resolve();
        }, SIGKILL_GRACE_MS);
        proc.once('exit', () => {
          clearTimeout(grace);
          resolve();
        });
      });
    }
    if (this.#tempCwd) {
      try {
        fs.rmSync(this.#tempCwd, { recursive: true, force: true });
      } catch {
        // Ignore cleanup failure
      }
      this.#tempCwd = undefined;
    }
  }

  #attachStdoutReader(proc: ChildProcessWithoutNullStreams): void {
    const toFrameError = (err: unknown): Error =>
      err instanceof SyntaxError
        ? new Error(`Malformed JSON-RPC frame from agy: ${String(err)}`)
        : err instanceof Error
          ? err
          : new Error(String(err));
    // Frame fragments are collected per frame and joined once when its newline arrives, so a
    // large frame costs one concat instead of one per chunk.
    let fragments: Buffer[] = [];
    let bufferedBytes = 0;
    const takeFrame = (): Buffer | undefined => {
      for (let i = 0; i < fragments.length; i++) {
        const newlineIdx = fragments[i]!.indexOf(0x0a);
        if (newlineIdx < 0) continue;
        const head = fragments[i]!.subarray(0, newlineIdx);
        const rest = fragments[i]!.subarray(newlineIdx + 1);
        const frame = fragments.length === 1 ? head : Buffer.concat([...fragments.slice(0, i), head]);
        fragments = rest.length > 0 ? [rest] : [];
        bufferedBytes = rest.length;
        return frame;
      }
      return undefined;
    };
    const dispatch = (frame: Buffer): void => {
      if (frame.byteLength > MAX_NDJSON_LINE_BYTES) {
        throw new Error(`ACP frame exceeded ${MAX_NDJSON_LINE_BYTES} bytes limit`);
      }
      const line = frame.toString('utf8').trim();
      if (!line) return;
      this.#handleIncomingMessage(JSON.parse(line) as JsonRpcWireMessage);
    };
    proc.stdout.on('data', (chunk: Buffer) => {
      fragments.push(chunk);
      bufferedBytes += chunk.byteLength;
      try {
        for (let frame = takeFrame(); frame !== undefined; frame = takeFrame()) dispatch(frame);
        if (bufferedBytes > MAX_NDJSON_LINE_BYTES) {
          throw new Error(`ACP frame exceeded ${MAX_NDJSON_LINE_BYTES} bytes limit`);
        }
      } catch (err) {
        fragments = [];
        bufferedBytes = 0;
        this.#handleFatalClose(toFrameError(err));
      }
    });
    // A frame still buffered at EOF has no newline; deliver it when it is complete JSON, drop
    // it when the dying process cut it short.
    proc.stdout.on('end', () => {
      if (bufferedBytes === 0) return;
      const frame = fragments.length === 1 ? fragments[0]! : Buffer.concat(fragments);
      fragments = [];
      bufferedBytes = 0;
      try {
        dispatch(frame);
      } catch (err) {
        if (!(err instanceof SyntaxError)) this.#handleFatalClose(toFrameError(err));
      }
    });
  }

  #handleIncomingMessage(msg: JsonRpcWireMessage): void {
    if (msg.method === 'session/request_permission') {
      const params = (msg.params ?? {}) as {
        toolCall?: { name?: string; rawInput?: Record<string, unknown> };
        options?: Array<{ kind?: string; optionId?: string }>;
      };
      const sessionId = msg.params?.sessionId;
      const session = typeof sessionId === 'string' ? this.#sessions.get(sessionId) : undefined;
      // Only tools this session registered on the DSH MCP bridge are ever approved; every
      // other request (agy built-ins, ambient MCP servers) is rejected once.
      const allowed = Boolean(
        session?.endpoint?.isAllowedPermissionRequest(params.toolCall?.name, params.toolCall?.rawInput),
      );
      const desiredKind = allowed ? 'allow_once' : 'reject_once';
      const selected = params.options?.find((opt) => opt.kind === desiredKind);
      if (msg.id !== undefined) {
        this.#writeJsonRpc({
          id: msg.id,
          result: {
            outcome: selected?.optionId
              ? { outcome: 'selected', optionId: selected.optionId }
              : { outcome: 'cancelled' },
          },
        });
      }
      return;
    }

    if (msg.method === 'session/update') {
      const sessionId = msg.params?.sessionId;
      if (typeof sessionId !== 'string') return;
      const session = this.#sessions.get(sessionId);
      if (!session || session.promptId === undefined) return;
      const update = (msg.params?.update ?? {}) as {
        sessionUpdate?: string;
        content?: { type?: string; text?: string };
        used?: number;
        size?: number;
        _meta?: { antigravity?: { turnUsage?: AcpUsageUpdate['turnUsage'] } };
      };
      const kind = update.sessionUpdate;
      if (kind === 'agent_thought_chunk' && update.content?.type === 'text' && update.content.text) {
        session.callbacks?.onThoughtDelta?.(update.content.text);
        return;
      }
      if (kind === 'agent_message_chunk' && update.content?.type === 'text' && update.content.text) {
        const upstreamError = classifyInBandAgyApiError(update.content.text);
        if (upstreamError) {
          // Trip circuit breaker immediately on attempt 1 so `agy` never hammers Google 7 more times
          this.cancelPrompt(sessionId);
          const pending = this.#pendingRpcs.get(session.promptId);
          this.#pendingRpcs.delete(session.promptId);
          pending?.reject(upstreamError);
          return;
        }
        if (isInBandStreamInterruptedNotice(update.content.text)) {
          return;
        }
        session.callbacks?.onTextDelta?.(update.content.text);
        return;
      }
      if (
        kind === 'usage_update' &&
        typeof update.used === 'number' &&
        typeof update.size === 'number'
      ) {
        session.callbacks?.onUsageUpdate?.({
          used: update.used,
          size: update.size,
          ...(update._meta?.antigravity?.turnUsage
            ? { turnUsage: update._meta.antigravity.turnUsage }
            : {}),
        });
      }
      return;
    }

    if (msg.method) {
      if (msg.id !== undefined) {
        this.#writeJsonRpc({
          id: msg.id,
          error: { code: -32601, message: `Unsupported client method: ${msg.method}` },
        });
      }
      return;
    }

    if (msg.id !== undefined) {
      const pending = this.#pendingRpcs.get(msg.id);
      if (!pending) return;
      this.#pendingRpcs.delete(msg.id);
      if (msg.error) {
        const detail = msg.error.message || JSON.stringify(msg.error);
        pending.reject(
          new AcpRpcError(msg.error.code, `ACP RPC error (${msg.error.code}): ${redactSensitive(detail)}`, msg.error.data),
        );
      } else {
        pending.resolve(msg.result);
      }
    }
  }

  #rpc<T>(method: string, params: Record<string, unknown>, timeoutMs?: number): SentRpc<T> {
    if (!this.alive) throw this.#closeError ?? new Error('dsh-agy-native: worker is not running');
    const id = ++this.#rpcId;
    const deferred = createDeferred<unknown>();
    this.#pendingRpcs.set(id, deferred);

    let timer: NodeJS.Timeout | undefined;
    if (timeoutMs && timeoutMs > 0) {
      timer = setTimeout(() => {
        if (this.#pendingRpcs.delete(id)) {
          deferred.reject(new Error(`ACP RPC '${method}' timed out after ${timeoutMs}ms`));
        }
      }, timeoutMs);
    }

    this.#writeJsonRpc({ id, method, params });
    return {
      id,
      // `T` is the caller's claim about the wire shape; nothing on this side can verify it.
      promise: deferred.promise.finally(() => {
        if (timer) clearTimeout(timer);
      }) as Promise<T>,
    };
  }

  /** Serialised stdin writes: a frame is only handed to the pipe after the previous one flushed. */
  #writeQueue: Promise<void> = Promise.resolve();

  #writeJsonRpc(payload: Record<string, unknown>): void {
    if (this.#closeError) throw this.#closeError;
    const line = JSON.stringify({ jsonrpc: '2.0', ...payload }) + '\n';
    this.#writeQueue = this.#writeQueue
      .then(() => this.#writeLine(line))
      .catch((err: unknown) => {
        // A broken pipe ends the host like a crash would; later writes then fail fast.
        this.#handleFatalClose(new Error(`Antigravity stdin write failed: ${errorMessage(err)}`));
      });
  }

  async #writeLine(line: string): Promise<void> {
    const stdin = this.#proc?.stdin;
    if (!stdin || this.#closeError) {
      throw this.#closeError ?? new Error('dsh-agy-native: cannot write to closed worker');
    }
    // `write() === false` means the pipe is full: wait for `drain` instead of buffering blindly.
    // A host that exits while we wait closes stdin; that must reject so the queue never hangs.
    if (!stdin.write(line)) {
      await new Promise<void>((resolve, reject) => {
        const onDrain = () => { cleanup(); resolve(); };
        const onError = (err: Error) => { cleanup(); reject(err); };
        const onClose = () => { cleanup(); reject(new Error('dsh-agy-native: agy stdin closed while waiting for drain')); };
        const cleanup = () => {
          stdin.removeListener('drain', onDrain);
          stdin.removeListener('error', onError);
          stdin.removeListener('close', onClose);
        };
        stdin.once('drain', onDrain);
        stdin.once('error', onError);
        stdin.once('close', onClose);
      });
    }
  }

  #handleFatalClose(error: Error, fatal = true): void {
    if (this.#closed) return;
    this.#closed = true;
    this.#closeError = error;
    for (const session of this.#sessions.values()) session.endpoint?.dispose();
    this.#sessions.clear();
    for (const pending of this.#pendingRpcs.values()) {
      pending.reject(error);
    }
    this.#pendingRpcs.clear();
    if (fatal) this.#onFatalClose?.(error, this);
  }

  #stderrSuffix(): string {
    const summary = summarizeStderr(this.#stderrTail);
    return summary ? ` — stderr: ${summary}` : '';
  }
}
