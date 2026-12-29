import type { Context } from '@deepseek-ai/cordis';
import type { ImageAttachmentRef } from '@deepseek-ai/dsh-attachment';
import type { LlmConfigurableProvider } from '@deepseek-ai/dsh-llm';
import { AgyAcpAdapter } from './adapter.js';
import { Config, DEFAULT_PROVIDER_ID, providerDisplayName, resolveAgyAcpConfig, toResolvedAgyAcpConfig, type PluginConfig } from './config.js';
import type { ImageBytesLoader } from './session-sync.js';

declare module '@deepseek-ai/cordis' {
  interface Fiber {
    /** The Loader row owning this fiber; its full `Entry` type lives in `@deepseek-ai/cordis-plugin-loader`, which this package does not depend on. */
    entry?: { options: { id: string } };
  }
}

export const name = 'dsh-agy-native';

export const inject = ['llm'] as const;

export { Config, AgyAcpAdapter, resolveAgyAcpConfig };

export function apply(ctx: Context, config: PluginConfig): void {
  const settings = () => toResolvedAgyAcpConfig(config);
  const initial = settings();

  const settingsNs = ctx.fiber.entry?.options.id ?? DEFAULT_PROVIDER_ID;

  let lastError: string | undefined;
  let disposed = false;

  const loadImage: ImageBytesLoader = async (
    ref: ImageAttachmentRef,
    signal?: AbortSignal,
  ) => {
    const attachments = ctx.get('attachments', false);
    if (!attachments) return undefined;
    const stored = await attachments.readImage(ref, signal);
    return {
      base64: Buffer.from(stored.data).toString('base64'),
      mimeType: stored.ref.mediaType,
    };
  };

  const homePath = ctx.get('dshHomePath');
  if (typeof homePath !== 'function') {
    throw new Error('dsh-agy-native: dshHomePath service unavailable; cannot locate the DSH cache directory');
  }

  // Plugin-owned AGY data root: `agy acp --gemini-dir` keeps every trajectory, brain and log
  // file the plugin causes out of the user's own ~/.gemini (which is never written or cleaned).
  const adapter = new AgyAcpAdapter({
    getConfig: settings,
    geminiDir: homePath('cache', 'dsh-agy-native', 'gemini'),
    cacheDir: homePath('cache', 'dsh-agy-native'),
    // Stable empty cwd: agy puts it in the system prompt, so a per-host temp dir would bust the cache on every resume.
    defaultWorkingDirectory: homePath('cache', 'dsh-agy-native', 'workspace'),
    // Which history step each ACP session last synced; losing it only weakens the rewind check.
    digestIndexPath: homePath('state', 'dsh-agy-native', 'session-digests.json'),
    loadImage,
    logger: ctx.logger,
    // Every probe-driven or config-driven change of the exposed catalog (ids, order, windows,
    // default efforts, tier) tells open selectors and settings to reload it.
    onCatalogChanged: () => {
      if (disposed) return;
      ctx.emit('llm/models-updated', initial.providerId);
    },
    onCatalogError: (err) => {
      if (disposed) return;
      if (err !== lastError) {
        lastError = err;
        directoryHandle.replace([makeDirectoryEntry(err)]);
      }
    },
    onTierUpdated: () => {
      if (disposed) return;
      adapterHandle.replace([initial.providerId]);
      directoryHandle.replace([makeDirectoryEntry(lastError)]);
    },
  });

  const makeDirectoryEntry = (error?: string): LlmConfigurableProvider => ({
    provider: initial.providerId,
    displayName: providerDisplayName(config.providerName.get(), adapter.catalog.tier?.name),
    settingsNs,
    settingsPath: [],
    declared: false,
    nativeAuth: {
      env: [],
      oauth: true,
    },
    ...(error ? { error } : {}),
  });
  const directoryHandle = ctx.llm.registerConfigurableProviders([makeDirectoryEntry()]);
  const adapterHandle = ctx.llm.registerAdapter([initial.providerId], adapter);

  // Return the disposal promise so the host awaits the ACP processes actually exiting
  // instead of dropping it as a dangling task.
  ctx.effect(() => () => {
    disposed = true;
    return adapter.dispose();
  });
}

export default {
  name,
  inject,
  Config,
  apply,
};
