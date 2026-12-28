import fs from 'node:fs';
import path from 'node:path';
import { ReasoningEffortId } from '@deepseek-ai/dsh-llm';
import type { LlmModelBadge, LlmModelInfo, LlmResolvedModelInfo } from '@deepseek-ai/dsh-llm';
import { DEFAULT_MAX_CONTEXT_WINDOW } from './config.js';
import { errorMessage, type AgyLogger } from './logging.js';
import {
  EFFORT_ORDER,
  type AcpAvailableModel,
  type AcpSubscriptionTier,
  type AgyEffortSlug,
  type AgyModelRule,
  type AgyReasoningLevel,
  type CatalogModelEntry,
  type CatalogSnapshot,
} from './types.js';

const EFFORT_LABELS: Record<AgyEffortSlug, { name: string; description: string }> = {
  minimal: { name: 'Minimal', description: 'Ultra-low latency with minimal thinking' },
  low: { name: 'Low', description: 'Fastest responses with minimal thinking budget' },
  medium: { name: 'Medium', description: 'Balanced reasoning depth and latency' },
  high: { name: 'High', description: 'Deep multi-step reasoning for complex engineering tasks' },
  extra: { name: 'Extra', description: 'Extended reasoning budget above High' },
  xhigh: { name: 'XHigh', description: 'Maximum extended thinking budget' },
  max: { name: 'Max', description: 'Unbounded maximum reasoning depth' },
};

const EFFORT_PATTERN = EFFORT_ORDER.join('|');
const EFFORT_SUFFIX_RE = new RegExp(`^(.+)-(${EFFORT_PATTERN})$`, 'i');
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
function effectiveContextWindow(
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

function isEffortSlug(value: string): value is AgyEffortSlug {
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

function tierBadge(tier?: AcpSubscriptionTier): LlmModelBadge | undefined {
  if (!tier?.name) return undefined;
  const lower = tier.name.toLowerCase();
  if (lower.includes('ultra')) return { text: 'Ultra', tone: 'success' };
  if (lower.includes('pro')) return { text: 'Pro', tone: 'info' };
  return { text: tier.name, tone: 'neutral' };
}

export interface AgyModelCatalogOptions {
  cacheDir?: string;
  /** Current policy, re-read on every build so volatile config edits apply without a restart; without one every family is exposed at the default cap. */
  getPolicy?: () => CatalogPolicy;
  logger?: AgyLogger;
  /** Fires whenever what `toLlmModelInfos()` exposes (ids, order, windows, defaults) or the tier changes. */
  onChange?: () => void;
}

/**
 * In-memory and disk-backed catalog of models discovered from official `agy acp`.
 */
export class AgyModelCatalog {
  #snapshot?: CatalogSnapshot;
  readonly #contextWindows = new Map<string, number>();
  readonly #cacheFilePath?: string;
  readonly #getPolicy: () => CatalogPolicy;
  readonly #logger?: AgyLogger;
  readonly #onChange?: () => void;
  /** Policy the current entries were built with. */
  #policySignature?: string;
  /** Exposed catalog (listed entries and tier) announced last. */
  #exposed?: string;
  /** `family:level` pairs already reported as ignored, so one misconfigured row warns once per process. */
  readonly #warnedDefaultEfforts = new Set<string>();

  constructor(opts?: AgyModelCatalogOptions) {
    this.#getPolicy = opts?.getPolicy || (() => ({ models: [], maxContextWindow: DEFAULT_MAX_CONTEXT_WINDOW }));
    this.#logger = opts?.logger;
    this.#onChange = opts?.onChange;
    // Without a cache directory the catalog lives in memory only (tests, programmatic use).
    // The plugin resolves the official DSH cache directory through the host's `dshHomePath`
    // service; this module never guesses a `~/.dsh` location on its own.
    this.#cacheFilePath = opts?.cacheDir
      ? path.join(opts.cacheDir, 'dsh-agy-native-catalog.json')
      : undefined;
    this.#loadFromDisk();
  }

  get snapshot(): CatalogSnapshot | undefined {
    return this.#snapshot;
  }

  get tier(): AcpSubscriptionTier | undefined {
    return this.#snapshot?.tier;
  }

  /** `usage_update.size` of any raw ID of a family is the family's window; recorded under both keys. */
  recordContextWindow(modelId: string, size: number): void {
    if (!Number.isFinite(size) || size <= 0) return;
    const familyId = familyIdOf(modelId);
    if (this.#contextWindows.get(modelId) === size && this.#contextWindows.get(familyId) === size) return;
    this.#contextWindows.set(modelId, size);
    this.#contextWindows.set(familyId, size);
    const policy = this.#getPolicy();
    if (this.#snapshot) {
      this.#snapshot = { ...this.#snapshot, entries: this.#entriesFor(this.#snapshot.rawModels, policy) };
    }
    this.#publish(this.#listedEntries(policy));
  }

  update(rawModels: readonly AcpAvailableModel[], tier?: AcpSubscriptionTier): CatalogSnapshot {
    const previous = this.#snapshot;
    const policy = this.#getPolicy();
    const merged = this.#withPinnedFamilies(rawModels, previous, policy);
    const next: CatalogSnapshot = {
      updatedAt: Date.now(),
      tier: tier ?? previous?.tier,
      rawModels: merged,
      entries: this.#entriesFor(merged, policy),
    };
    this.#snapshot = next;
    this.#saveToDisk(next);
    this.#publish(this.#listedEntries(policy));
    return next;
  }

  toLlmModelInfos(provider: string): LlmModelInfo[] {
    const policy = this.#syncPolicy();
    if (!this.#snapshot) return [];
    const badge = tierBadge(this.#snapshot.tier);
    const listed = this.#listedEntries(policy);
    this.#publish(listed);
    return listed.map((entry) => ({
      provider,
      id: entry.id,
      name: entry.name,
      ...(entry.description ? { description: entry.description } : {}),
      inputModalities: ['text', 'image'] as const,
      ...(badge ? { badge } : {}),
    }));
  }

  /**
   * Map a DSH `(model, reasoningEffort)` pair to the exact ACP `modelId` accepted by `agy`.
   * Accepts both grouped family IDs (`gemini-4-carbon` + `high`) and raw IDs (`gemini-4-carbon-high`).
   */
  resolveRawModelId(model: string, reasoningEffort?: string): string {
    this.#syncPolicy();
    const entries = this.#snapshot?.entries ?? [];
    const entry = entries.find((entry) => entry.id === model);
    if (entry) {
      if (!('effortToRawModelId' in entry)) return entry.id;
      if (reasoningEffort) {
        const slug = reasoningEffort.toLowerCase();
        const matched = isEffortSlug(slug) ? entry.effortToRawModelId.get(slug) : undefined;
        if (matched) return matched;
      }
      return entry.effortToRawModelId.get(entry.defaultEffort)!;
    }

    // Check if caller passed a raw ID directly or if a single-variant model matches base prefix
    const rawMatch = this.#snapshot?.rawModels.find((rawModel) => rawModel.modelId === model);
    if (rawMatch) return rawMatch.modelId;

    // Only synthesize `${model}-${effort}` when the catalog is loaded and actually
    // advertises that raw ID. When the catalog has not been populated yet, return
    // the base model ID so callers can re-resolve once the catalog is loaded.
    if (this.#snapshot && reasoningEffort && !EFFORT_SUFFIX_RE.test(model)) {
      const candidate = `${model}-${reasoningEffort.toLowerCase()}`;
      if (this.#snapshot.rawModels.some((rawModel) => rawModel.modelId === candidate)) {
        return candidate;
      }
    }
    return model;
  }

  toResolvedModelInfo(provider: string, model: string): LlmResolvedModelInfo {
    const policy = this.#syncPolicy();
    const entries = this.#snapshot?.entries ?? [];
    const entry = entries.find((entry) => entry.id === model);
    if (entry) {
      const base = {
        provider,
        id: entry.id,
        name: entry.name,
        ...(entry.description ? { description: entry.description } : {}),
        inputModalities: ['text', 'image'] as const,
        systemPromptUpdate: 'in-history' as const,
        context: { contextWindow: entry.contextWindow },
      };
      if (!('effortToRawModelId' in entry)) return base;
      const efforts = [...entry.effortToRawModelId.keys()].map((slug) => ({
        id: ReasoningEffortId(slug),
        name: EFFORT_LABELS[slug].name,
        description: EFFORT_LABELS[slug].description,
      }));
      return {
        ...base,
        reasoning: { efforts, defaultEffort: ReasoningEffortId(entry.defaultEffort) },
      };
    }

    // Raw model ID passed directly (e.g. `gemini-4-carbon-medium` in subagent config)
    const rawModel = this.#snapshot?.rawModels.find((rawModel) => rawModel.modelId === model);
    return {
      provider,
      id: model,
      name: rawModel?.name ?? model,
      ...(rawModel?.description ? { description: rawModel.description } : {}),
      inputModalities: ['text', 'image'] as const,
      systemPromptUpdate: 'in-history' as const,
      context: {
        contextWindow: effectiveContextWindow(policy, this.#contextWindows, familyIdOf(model), model),
      },
    };
  }

  /** Families DSH may pick: the `models[]` whitelist in its order, or every family when it is empty. */
  #listedEntries(policy: CatalogPolicy): readonly CatalogModelEntry[] {
    const entries = this.#snapshot?.entries ?? [];
    if (policy.models.length === 0) return entries;
    const byId = new Map(entries.map((entry) => [entry.id, entry]));
    return policy.models.flatMap((rule) => {
      const entry = byId.get(rule.id);
      return entry ? [entry] : [];
    });
  }

  /**
   * A family named in `models[]` whose probe came back incomplete stays whole: every raw model of that
   * family the previous catalog (restored from the disk cache at start) knows and this probe lacks is
   * merged back by model ID, whether the whole family is missing or it shrank to a single reasoning
   * level (which would otherwise collapse the family into a standalone model). agy itself decides on
   * `session/set_model` whether it still serves a level. Never a provider error: a flapping probe
   * must not turn the settings page red.
   */
  #withPinnedFamilies(
    rawModels: readonly AcpAvailableModel[],
    previous: CatalogSnapshot | undefined,
    policy: CatalogPolicy,
  ): AcpAvailableModel[] {
    const merged = [...rawModels];
    const advertised = new Set(rawModels.map((rawModel) => rawModel.modelId));
    for (const rule of policy.models) {
      const familyPresent = rawModels.some((rawModel) => familyIdOf(rawModel.modelId) === rule.id);
      const known = previous?.entries.find((entry) => entry.id === rule.id);
      if (!known || !previous) {
        if (!familyPresent) {
          this.#logger?.warn(`catalog: models[] lists '${rule.id}', which agy has not advertised`);
        }
        continue;
      }
      const rawIds = new Set([
        known.id,
        ...('effortToRawModelId' in known ? known.effortToRawModelId.values() : []),
      ]);
      const missing = previous.rawModels.filter((rawModel) => rawIds.has(rawModel.modelId) && !advertised.has(rawModel.modelId));
      if (missing.length === 0) continue;
      merged.push(...missing);
      this.#logger?.warn(
        familyPresent
          ? `catalog: models[] family '${rule.id}' came back with fewer reasoning levels in this agy catalog probe; kept from the previous catalog: ${missing.map((rawModel) => rawModel.modelId).join(', ')}`
          : `catalog: models[] family '${rule.id}' is missing from this agy catalog probe; kept from the previous catalog`,
      );
    }
    return merged;
  }

  /** Entries under the given policy and observed windows; remembers the policy applied and warns once per ignored row default. */
  #entriesFor(rawModels: readonly AcpAvailableModel[], policy: CatalogPolicy): CatalogModelEntry[] {
    this.#policySignature = JSON.stringify(policy);
    const entries = buildCatalogEntries(rawModels, policy, this.#contextWindows);
    for (const entry of entries) {
      if (!('effortToRawModelId' in entry)) continue;
      // Only a `models[]` row's explicit level is worth a warning; the route-level `reasoning` is a
      // general preference that families without the level simply ignore.
      const requested = policy.models.find((rule) => rule.id === entry.id)?.reasoning;
      const warnKey = `${entry.id}:${requested}`;
      if (requested && !entry.effortToRawModelId.has(requested) && !this.#warnedDefaultEfforts.has(warnKey)) {
        this.#warnedDefaultEfforts.add(warnKey);
        this.#logger?.warn(
          `catalog: '${entry.id}' offers no '${requested}' reasoning level; its default stays '${entry.defaultEffort}'`,
        );
      }
    }
    return entries;
  }

  /** The current policy, rebuilding the entries first when it changed since they were built (a volatile config edit). */
  #syncPolicy(): CatalogPolicy {
    const policy = this.#getPolicy();
    if (!this.#snapshot || JSON.stringify(policy) === this.#policySignature) return policy;
    this.#snapshot = { ...this.#snapshot, entries: this.#entriesFor(this.#snapshot.rawModels, policy) };
    return policy;
  }

  /** Announce the exposed catalog when it or the tier differs from the last announcement. */
  #publish(listed: readonly CatalogModelEntry[]): void {
    const signature = JSON.stringify({
      tier: this.#snapshot?.tier?.name,
      models: listed.map((entry) => [
        entry.id,
        entry.name,
        entry.description ?? null,
        entry.contextWindow,
        ...('effortToRawModelId' in entry
          ? [entry.defaultEffort, ...entry.effortToRawModelId.keys()]
          : []),
      ]),
    });
    if (signature === this.#exposed) return;
    this.#exposed = signature;
    this.#onChange?.();
  }

  #loadFromDisk(): void {
    if (!this.#cacheFilePath) return;
    try {
      if (!fs.existsSync(this.#cacheFilePath)) return;
      const parsed = JSON.parse(fs.readFileSync(this.#cacheFilePath, 'utf8')) as {
        updatedAt?: number;
        tier?: AcpSubscriptionTier;
        rawModels?: AcpAvailableModel[];
      };
      if (!Array.isArray(parsed.rawModels) || parsed.rawModels.length === 0) return;
      this.#snapshot = {
        updatedAt: parsed.updatedAt ?? Date.now(),
        tier: parsed.tier,
        rawModels: parsed.rawModels,
        entries: this.#entriesFor(parsed.rawModels, this.#getPolicy()),
      };
    } catch (error) {
      // Pinned families rely on this cache: losing it must be visible.
      this.#logger?.warn(
        `catalog: cache ${this.#cacheFilePath} is unreadable (${errorMessage(error)}); starting without a previous catalog`,
      );
    }
  }

  #saveToDisk(snapshot: CatalogSnapshot): void {
    if (!this.#cacheFilePath) return;
    try {
      const dir = path.dirname(this.#cacheFilePath);
      fs.mkdirSync(dir, { recursive: true });
      const tmpPath = `${this.#cacheFilePath}.${process.pid}.tmp`;
      fs.writeFileSync(
        tmpPath,
        JSON.stringify(
          {
            updatedAt: snapshot.updatedAt,
            tier: snapshot.tier,
            rawModels: snapshot.rawModels,
          },
          null,
          2,
        ),
        'utf8',
      );
      fs.renameSync(tmpPath, this.#cacheFilePath);
    } catch (error) {
      this.#logger?.warn(
        `catalog: could not write cache ${this.#cacheFilePath}: ${errorMessage(error)}`,
      );
    }
  }
}
