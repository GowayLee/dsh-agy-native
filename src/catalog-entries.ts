import type { LlmModelBadge } from '@deepseek-ai/dsh-llm';
import {
  EFFORT_ORDER,
  type AcpAvailableModel,
  type AcpSubscriptionTier,
  type AgyEffortSlug,
  type AgyModelRule,
  type AgyReasoningLevel,
  type CatalogModelEntry,
} from './types.js';

export const EFFORT_LABELS: Record<AgyEffortSlug, { name: string; description: string }> = {
  minimal: { name: 'Minimal', description: 'Ultra-low latency with minimal thinking' },
  low: { name: 'Low', description: 'Fastest responses with minimal thinking budget' },
  medium: { name: 'Medium', description: 'Balanced reasoning depth and latency' },
  high: { name: 'High', description: 'Deep multi-step reasoning for complex engineering tasks' },
  extra: { name: 'Extra', description: 'Extended reasoning budget above High' },
  xhigh: { name: 'XHigh', description: 'Maximum extended thinking budget' },
  max: { name: 'Max', description: 'Unbounded maximum reasoning depth' },
};

const EFFORT_PATTERN = EFFORT_ORDER.join('|');
export const EFFORT_SUFFIX_RE = new RegExp(`^(.+)-(${EFFORT_PATTERN})$`, 'i');
const PAREN_EFFORT_NAME_RE = new RegExp(`\\s*\\((${EFFORT_PATTERN})\\)\\s*$`, 'i');

function clampEffectiveContextWindow(rawWindow: number, maxContextWindow: number): number {
  return maxContextWindow > 0 ? Math.min(rawWindow, maxContextWindow) : rawWindow;
}

function defaultContextWindowForModel(modelId: string): number {
  const lower = modelId.toLowerCase();
  let raw = 131_072;
  if (lower.startsWith('gemini-')) raw = 1_048_576;
  else if (lower.startsWith('claude-')) raw = 200_000;
  return raw;
}

/** One window rule for every route: a `models[]` row's absolute window, else the observed `usage_update.size` (raw ID, then family), else the family default, capped by `maxContextWindow`. */
export function effectiveContextWindow(
  policy: CatalogPolicy,
  observedContextWindows: ReadonlyMap<string, number> | undefined,
  familyId: string,
  rawModelId: string,
): number {
  const absolute = policy.models.find((rule) => rule.id === familyId)?.contextWindow;
  if (absolute) return absolute;
  const rawWindow =
    observedContextWindows?.get(rawModelId) ??
    observedContextWindows?.get(familyId) ??
    defaultContextWindowForModel(familyId);
  return clampEffectiveContextWindow(rawWindow, policy.maxContextWindow);
}

export function isEffortSlug(value: string): value is AgyEffortSlug {
  return EFFORT_ORDER.some((slug) => slug === value);
}

/** Family a raw `agy` modelId belongs to: `gemini-4-neon-xhigh` → `gemini-4-neon`; any other ID is its own family. */
export function familyIdOf(modelId: string): string {
  const match = EFFORT_SUFFIX_RE.exec(modelId);
  return match ? match[1]! : modelId;
}

function chooseDefaultEffort(
  familyId: string,
  efforts: ReadonlyMap<AgyEffortSlug, string>,
  firstSeen: AgyEffortSlug,
): AgyEffortSlug {
  if (familyId.includes('hydrogen') && efforts.has('high')) return 'high';
  if (efforts.has('medium')) return 'medium';
  return firstSeen;
}

/** dsh-llm rejects a default effort the family does not offer, so a configured level only applies when present. */
function resolveDefaultEffort(
  familyId: string,
  efforts: ReadonlyMap<AgyEffortSlug, string>,
  firstSeen: AgyEffortSlug,
  requested: AgyReasoningLevel | undefined,
): AgyEffortSlug {
  if (requested && efforts.has(requested)) return requested;
  return chooseDefaultEffort(familyId, efforts, firstSeen);
}

/** How the plugin configuration shapes the catalog; re-read on every build so volatile edits apply live. */
export interface CatalogPolicy {
  /** Families exposed to DSH, in this order; empty exposes every family agy advertises. */
  models: readonly AgyModelRule[];
  /** Default effort for families whose `models[]` row names none. */
  reasoning?: AgyReasoningLevel;
  /** Window cap for families without an absolute `models[].contextWindow` (0 = uncapped). */
  maxContextWindow: number;
}

/**
 * Group raw ACP `availableModels` into clean DSH model families with `reasoningEfforts`
 * while preserving standalone models (`gemini-pro-orchestrator`, single-effort models, etc.).
 */
export function buildCatalogEntries(
  rawModels: readonly AcpAvailableModel[],
  policy: CatalogPolicy,
  observedContextWindows?: ReadonlyMap<string, number>,
): CatalogModelEntry[] {
  interface DraftGroup {
    familyId: string;
    baseName: string;
    rawItems: AcpAvailableModel[];
    efforts: Map<AgyEffortSlug, string>;
    firstEffort?: AgyEffortSlug;
  }

  const orderedKeys: string[] = [];
  const groups = new Map<string, DraftGroup>();

  for (const rawModel of rawModels) {
    if (!rawModel.modelId) continue;
    const match = EFFORT_SUFFIX_RE.exec(rawModel.modelId);
    if (match) {
      const familyId = match[1]!;
      const effort = match[2]!.toLowerCase() as AgyEffortSlug;
      let group = groups.get(familyId);
      if (!group) {
        group = {
          familyId,
          baseName: (rawModel.name || familyId).replace(PAREN_EFFORT_NAME_RE, '').trim(),
          rawItems: [],
          efforts: new Map(),
          firstEffort: effort,
        };
        groups.set(familyId, group);
        orderedKeys.push(familyId);
      }
      group.rawItems.push(rawModel);
      group.efforts.set(effort, rawModel.modelId);
    } else {
      const key = `standalone:${rawModel.modelId}`;
      if (!groups.has(key)) {
        groups.set(key, {
          familyId: rawModel.modelId,
          baseName: rawModel.name || rawModel.modelId,
          rawItems: [rawModel],
          efforts: new Map(),
        });
        orderedKeys.push(key);
      }
    }
  }

  const entries: CatalogModelEntry[] = [];
  for (const key of orderedKeys) {
    const group = groups.get(key)!;
    if (group.efforts.size >= 2) {
      const sortedEfforts = new Map<AgyEffortSlug, string>();
      for (const slug of EFFORT_ORDER) {
        const rawId = group.efforts.get(slug);
        if (rawId) sortedEfforts.set(slug, rawId);
      }
      const requested = policy.models.find((rule) => rule.id === group.familyId)?.reasoning;
      const defaultEffort = resolveDefaultEffort(
        group.familyId,
        sortedEfforts,
        group.firstEffort!,
        requested ?? policy.reasoning,
      );
      const defaultRawId = sortedEfforts.get(defaultEffort)!;

      entries.push({
        id: group.familyId,
        name: group.baseName,
        description: group.rawItems[0]!.description,
        effortToRawModelId: sortedEfforts,
        defaultEffort,
        contextWindow: effectiveContextWindow(policy, observedContextWindows, group.familyId, defaultRawId),
      });
    } else {
      const rawModel = group.rawItems[0]!;
      entries.push({
        id: rawModel.modelId,
        name: rawModel.name || rawModel.modelId,
        description: rawModel.description,
        contextWindow: effectiveContextWindow(policy, observedContextWindows, rawModel.modelId, rawModel.modelId),
      });
    }
  }

  return entries;
}

export function tierBadge(tier?: AcpSubscriptionTier): LlmModelBadge | undefined {
  if (!tier?.name) return undefined;
  const lower = tier.name.toLowerCase();
  if (lower.includes('ultra')) return { text: 'Ultra', tone: 'success' };
  if (lower.includes('pro')) return { text: 'Pro', tone: 'info' };
  return { text: tier.name, tone: 'neutral' };
}
