import type { TokenUsage } from '@deepseek-ai/dsh-llm';
import type { AcpPromptUsage } from './types.js';

export function mapAcpUsageToDsh(usage: AcpPromptUsage): TokenUsage {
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
  // agy 1.6.4: output already contains thought and total = input + cachedRead + cachedWrite + output.
  // Keep the dsh-token-meter invariants `reasoningTokens <= outputTokens` and
  // `totalTokens === knownPrompt + outputTokens`.
  const outputTokens = Math.max(rawOutput, reasoningTokens ?? 0);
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

/**
 * Tokens of the LLM step(s) between two cumulative agy turn-usage snapshots. agy 1.6.4 reports
 * `usage_update._meta.antigravity.turnUsage` after every model call of one `session/prompt` as a
 * running total over that prompt (the final `PromptResponse.usage` equals the last one), so the
 * step's own usage is the exact difference to the previous snapshot. A bucket that went
 * backwards (agy reset its counter) contributes nothing; nothing is ever estimated.
 * Undefined without a `current` snapshot; a snapshot without counters maps to an all-zero usage
 * that callers skip (`hasTokens`).
 */
export function diffTurnUsage(
  previous: AcpPromptUsage | undefined,
  current: AcpPromptUsage | undefined,
): TokenUsage | undefined {
  if (!current) return undefined;
  const gain = (key: keyof AcpPromptUsage): number | undefined => {
    const after = current[key];
    if (typeof after !== 'number') return undefined;
    const before = previous?.[key];
    return Math.max(0, Math.round(after) - (typeof before === 'number' ? Math.round(before) : 0));
  };
  return mapAcpUsageToDsh({
    inputTokens: gain('inputTokens'),
    outputTokens: gain('outputTokens'),
    cachedReadTokens: gain('cachedReadTokens'),
    cachedWriteTokens: gain('cachedWriteTokens'),
    thoughtTokens: gain('thoughtTokens'),
    totalTokens: gain('totalTokens'),
  });
}

/** Type guard: a mapped usage that carries any tokens at all. */
export function hasTokens(usage: TokenUsage | undefined): usage is TokenUsage {
  return (usage?.totalTokens ?? 0) > 0;
}
