import {
  LlmAdapter,
  type GenerateOptions,
  type LlmModelInfo,
  type LlmProviderInfo,
  type LlmResolvedModelInfo,
  type StreamChunk,
} from '@deepseek-ai/dsh-llm';
import { AgyModelCatalog } from './catalog.js';
import { providerDisplayName } from './config.js';
import { errorMessage, type AgyLogger } from './logging.js';
import { LoopbackMcpBridge } from './mcp-bridge.js';
import { extractReplayMetadata } from './session-plan.js';
import type { ImageBytesLoader } from './session-sync.js';
import type { ResolvedAgyAcpConfig } from './types.js';
import type { HostStaleReasonProbe } from './shared-transport.js';
import { AgyWorkerPool } from './worker-pool.js';

/**
 * Native DeepSeek Harness `LlmAdapter` backed exclusively by the local official
 * Antigravity CLI (`agy acp --stdio`) and a loopback Streamable-HTTP Eager MCP bridge.
 */
export class AgyAcpAdapter extends LlmAdapter {
  readonly #getConfig: () => ResolvedAgyAcpConfig;
  readonly #catalog: AgyModelCatalog;
  readonly #mcpBridge: LoopbackMcpBridge;
  readonly #pool: AgyWorkerPool;
  #lastTierName?: string;
  #onCatalogError?: (error: string | undefined) => void;
  #onTierUpdated?: () => void;

  constructor(opts: {
    getConfig: () => ResolvedAgyAcpConfig;
    /** Catalog cache directory (`dshHomePath('cache', 'dsh-agy-native')`); in memory only when absent. */
    cacheDir?: string;
    mcpBridge?: LoopbackMcpBridge;
    loadImage?: ImageBytesLoader;
    logger?: AgyLogger;
    hostStaleReasonProbe?: HostStaleReasonProbe;
    transportIdleGraceMs?: number;
    /** Plugin-owned AGY data root (`--gemini-dir`), normally `dshHomePath('cache', 'dsh-agy-native', 'gemini')`. */
    geminiDir?: string;
    /**
     * Working directory used when `workingDirectory` is empty, normally `dshHomePath('cache', 'dsh-agy-native', 'workspace')`.
     * `agy` writes the cwd into its system prompt, so it must stay the same across hosts for `session/resume` to hit the prefix cache.
     * Without it each host gets a throwaway temp directory.
     */
    defaultWorkingDirectory?: string;
    /** Persisted session digest index file (`dshHomePath('state', 'dsh-agy-native', 'session-digests.json')`); in memory only when absent. */
    digestIndexPath?: string;
    onCatalogError?: (error: string | undefined) => void;
    /** The discovered tier changed, so the provider's display name changed with it. */
    onTierUpdated?: () => void;
    /** The exposed catalog (ids, order, windows, default efforts, tier) changed; DSH reloads `listModels()`. */
    onCatalogChanged?: () => void;
  }) {
    super();
    const baseConfig = opts.getConfig;
    const { geminiDir, defaultWorkingDirectory } = opts;
    this.#getConfig = () => {
      const config = baseConfig();
      return {
        ...config,
        ...(geminiDir ? { geminiDir } : {}),
        ...(!config.workingDirectory && defaultWorkingDirectory ? { workingDirectory: defaultWorkingDirectory } : {}),
      };
    };
    // The adapter owns the catalog so its policy always follows the live config; the cache
    // directory is the only thing a host contributes.
    this.#catalog = new AgyModelCatalog({
      cacheDir: opts.cacheDir,
      getPolicy: () => {
        const config = this.#getConfig();
        return {
          models: config.models,
          ...(config.reasoning ? { reasoning: config.reasoning } : {}),
          maxContextWindow: config.maxContextWindow,
        };
      },
      logger: opts.logger,
      onChange: opts.onCatalogChanged,
    });
    this.#lastTierName = this.#catalog.tier?.name;
    this.#mcpBridge = opts.mcpBridge ?? new LoopbackMcpBridge();
    this.#onCatalogError = opts.onCatalogError;
    this.#onTierUpdated = opts.onTierUpdated;
    this.#pool = new AgyWorkerPool({
      getConfig: this.#getConfig,
      mcpBridge: this.#mcpBridge,
      catalog: this.#catalog,
      loadImage: opts.loadImage,
      logger: opts.logger,
      hostStaleReasonProbe: opts.hostStaleReasonProbe,
      transportIdleGraceMs: opts.transportIdleGraceMs,
      digestIndexPath: opts.digestIndexPath,
    });
  }

  get catalog(): AgyModelCatalog {
    return this.#catalog;
  }

  override providerInfo(provider: string): LlmProviderInfo {
    return {
      id: provider,
      name: providerDisplayName(this.#getConfig().providerName, this.#catalog.tier?.name),
    };
  }

  override async listModels(provider: string): Promise<readonly LlmModelInfo[]> {
    try {
      await this.#pool.ensureCatalogLoaded();
      this.#onCatalogError?.(undefined);
    } catch (err) {
      this.#onCatalogError?.(errorMessage(err));
      if (!this.#catalog.snapshot) return [];
    }
    // A volatile config edit (models[], reasoning, maxContextWindow) applies to the exposed
    // list here and, when it changes what is exposed, is announced so open selectors reload.
    const infos = this.#catalog.toLlmModelInfos(provider);
    this.#notifyTierIfChanged();
    return infos;
  }

  #notifyTierIfChanged(): void {
    const nextTier = this.#catalog.tier?.name;
    if (nextTier !== this.#lastTierName) {
      this.#lastTierName = nextTier;
      this.#onTierUpdated?.();
    }
  }

  override async resolveModel(
    provider: string,
    model: string,
    signal?: AbortSignal,
  ): Promise<LlmResolvedModelInfo> {
    if (signal?.aborted) {
      throw signal.reason ?? new Error('Model resolution aborted');
    }
    if (!this.#catalog.snapshot) {
      try {
        await Promise.race([
          this.#pool.ensureCatalogLoaded(),
          ...(signal
            ? [
                new Promise<never>((_, reject) => {
                  signal.addEventListener(
                    'abort',
                    () => reject(signal.reason ?? new Error('Model resolution aborted')),
                    { once: true },
                  );
                }),
              ]
            : []),
        ]);
        this.#onCatalogError?.(undefined);
      } catch (err) {
        if (signal?.aborted) throw err;
        this.#onCatalogError?.(errorMessage(err));
      }
    }
    return this.#catalog.toResolvedModelInfo(provider, model);
  }

  override stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    // Throttled (once per hour) age sweep: the first stream of a process is the host start. It
    // runs concurrently with this request, so the sessions its history may resume are protected.
    const referenced = new Set<string>();
    for (const message of options.messages) {
      const replay = extractReplayMetadata(message);
      if (replay?.acpSessionId) referenced.add(replay.acpSessionId);
    }
    void this.#pool.sweepAgedStorage(referenced);
    return this.#pool.stream(options);
  }

  async dispose(): Promise<void> {
    await this.#pool.dispose();
    await this.#mcpBridge.close();
  }
}
