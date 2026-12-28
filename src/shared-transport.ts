import { AcpWorkerClient } from './acp-client.js';
import { resolveAgyBinary, supportsProcessPerSession } from './binary.js';
import { type AgyLogger, noopLogger, redactSensitive } from './logging.js';
import type { ResolvedAgyAcpConfig } from './types.js';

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
  /** Hosts being shut down (retired or fatally closed); `dispose()` waits for every one. */
  readonly #closing = new Set<Promise<void>>();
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
    // #open() disposes a client that failed to start; here only its settling matters.
    await Promise.allSettled([this.#opening]);
    this.#bindings.clear();
    const hosts = [...this.#retiring.keys(), ...this.#current ? [this.#current] : []];
    this.#retiring.clear();
    this.#current = undefined;
    await Promise.allSettled([...hosts.map((host) => host.dispose()), ...this.#closing]);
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
    // A malformed frame or a broken stdin leaves the process running: reap it and its temp cwd.
    this.#reap(host);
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
    this.#reap(client);
  }

  #reap(host: AcpWorkerClient): void {
    const closing = host.dispose().finally(() => this.#closing.delete(closing));
    this.#closing.add(closing);
  }
}
