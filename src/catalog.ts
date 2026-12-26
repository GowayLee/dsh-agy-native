import fs from 'node:fs';
import path from 'node:path';
import { ReasoningEffortId } from '@deepseek-ai/dsh-llm';
import type { LlmModelBadge, LlmModelInfo, LlmResolvedModelInfo } from '@deepseek-ai/dsh-llm';
import type { AgyLogger } from './logging.js';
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

/**
 * Default effective context window cap advertised to DSH so DSH's own visible compaction
 * (`0.8 × 500k = 400k`) runs cleanly before `agy` hits its silent ~500k internal `CHECKPOINT`.
 */
export const AGY_PRE_CHECKPOINT_CONTEXT_CAP = 500_000;

export function clampEffectiveContextWindow(
  rawWindow: number,
  maxContextWindow = AGY_PRE_CHECKPOINT_CONTEXT_CAP,
): number {
  const safeRaw = Math.max(1, Math.round(rawWindow));
  if (maxContextWindow > 0) {
    return Math.min(safeRaw, Math.round(maxContextWindow));
  }
  return safeRaw;
}

export function defaultContextWindowForModel(
  modelId: string,
  maxContextWindow = AGY_PRE_CHECKPOINT_CONTEXT_CAP,
): number {
  const lower = modelId.toLowerCase();
  let raw = 131_072;
  if (lower.startsWith('gemini-')) raw = 1_048_576;
  else if (lower.startsWith('claude-')) raw = 200_000;
  return clampEffectiveContextWindow(raw, maxContextWindow);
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
  if (efforts.has(firstSeen)) return firstSeen;
  for (const slug of EFFORT_ORDER) {
    if (efforts.has(slug)) return slug;
  }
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
  /** A `models[]` row's absolute window bypasses the cap; everything else is capped. */
  const windowOf = (familyId: string, defaultRawId: string): number => {
    const absolute = policy.models.find((rule) => rule.id === familyId)?.contextWindow;
    if (absolute) return absolute;
    const raw =
      observedContextWindows?.get(defaultRawId) ??
      observedContextWindows?.get(familyId) ??
      defaultContextWindowForModel(familyId, 0);
    return clampEffectiveContextWindow(raw, policy.maxContextWindow);
  };
  interface DraftGroup {
    familyId: string;
    baseName: string;
    rawItems: AcpAvailableModel[];
    efforts: Map<AgyEffortSlug, string>;
    firstEffort?: AgyEffortSlug;
  }

  const orderedKeys: string[] = [];
  const groups = new Map<string, DraftGroup>();

  for (const raw of rawModels) {
    if (!raw.modelId) continue;
    const match = EFFORT_SUFFIX_RE.exec(raw.modelId);
    if (match) {
      const familyId = match[1]!;
      const effort = match[2]!.toLowerCase() as AgyEffortSlug;
      let group = groups.get(familyId);
      if (!group) {
        group = {
          familyId,
          baseName: (raw.name || familyId).replace(PAREN_EFFORT_NAME_RE, '').trim(),
          rawItems: [],
          efforts: new Map(),
          firstEffort: effort,
        };
        groups.set(familyId, group);
        orderedKeys.push(familyId);
      }
      group.rawItems.push(raw);
      group.efforts.set(effort, raw.modelId);
    } else {
      const key = `standalone:${raw.modelId}`;
      if (!groups.has(key)) {
        groups.set(key, {
          familyId: raw.modelId,
          baseName: raw.name || raw.modelId,
          rawItems: [raw],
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
        group.firstEffort ?? 'medium',
        requested ?? policy.reasoning,
      );
      const defaultRawId = sortedEfforts.get(defaultEffort) ?? group.rawItems[0]!.modelId;

      entries.push({
        id: group.familyId,
        name: group.baseName,
        description: group.rawItems[0]?.description,
        effortToRawModelId: sortedEfforts,
        defaultEffort,
        contextWindow: windowOf(group.familyId, defaultRawId),
      });
    } else {
      const raw = group.rawItems[0]!;
      entries.push({
        id: raw.modelId,
        name: raw.name || raw.modelId,
        description: raw.description,
        effortToRawModelId: new Map(),
        standaloneRawModelId: raw.modelId,
        contextWindow: windowOf(raw.modelId, raw.modelId),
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
  /** Current policy, re-read on every build so volatile config edits apply without a restart. */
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

  constructor(opts?: string | AgyModelCatalogOptions) {
    const cacheDir = typeof opts === 'string' ? opts : opts?.cacheDir;
    this.#getPolicy =
      (typeof opts === 'object' && opts?.getPolicy) ||
      (() => ({ models: [], maxContextWindow: AGY_PRE_CHECKPOINT_CONTEXT_CAP }));
    this.#logger = typeof opts === 'object' ? opts?.logger : undefined;
    this.#onChange = typeof opts === 'object' ? opts?.onChange : undefined;
    // Without a cache directory the catalog lives in memory only (tests, programmatic use).
    // The plugin resolves the official DSH cache directory through the host's `dshHomePath`
    // service; this module never guesses a `~/.dsh` location on its own.
    this.#cacheFilePath = cacheDir ? path.join(cacheDir, 'dsh-agy-native-catalog.json') : undefined;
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
    this.#rebuild();
    this.#publish();
  }

  update(rawModels: readonly AcpAvailableModel[], tier?: AcpSubscriptionTier): CatalogSnapshot {
    const previous = this.#snapshot;
    const merged = this.#withPinnedFamilies(rawModels, previous);
    const next: CatalogSnapshot = {
      updatedAt: Date.now(),
      tier: tier ?? previous?.tier,
      rawModels: merged,
      entries: this.#entriesFor(merged),
    };
    this.#snapshot = next;
    this.#saveToDisk(next);
    this.#publish();
    return next;
  }

  /** Announce the exposed catalog again; true when it differs from what was announced last. */
  refresh(): boolean {
    this.#syncPolicy();
    return this.#publish();
  }

  toLlmModelInfos(provider: string): LlmModelInfo[] {
    this.#syncPolicy();
    if (!this.#snapshot) return [];
    const badge = tierBadge(this.#snapshot.tier);
    return this.#listedEntries().map((entry) => ({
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
    const family = entries.find((e) => e.id === model);
    if (family) {
      if (family.effortToRawModelId.size > 0) {
        if (reasoningEffort) {
          const matched = family.effortToRawModelId.get(reasoningEffort.toLowerCase() as AgyEffortSlug);
          if (matched) return matched;
        }
        const fallbackEffort = family.defaultEffort ?? 'medium';
        return (
          family.effortToRawModelId.get(fallbackEffort) ??
          family.effortToRawModelId.values().next().value!
        );
      }
      return family.standaloneRawModelId ?? family.id;
    }

    // Check if caller passed a raw ID directly or if a single-variant model matches base prefix
    const rawMatch = this.#snapshot?.rawModels.find((m) => m.modelId === model);
    if (rawMatch) return rawMatch.modelId;

    // Only synthesize `${model}-${effort}` when the catalog is loaded and actually
    // advertises that raw ID. When the catalog has not been populated yet, return
    // the base model ID so callers can re-resolve once the catalog is loaded.
    if (this.#snapshot && reasoningEffort && !EFFORT_SUFFIX_RE.test(model)) {
      const candidate = `${model}-${reasoningEffort.toLowerCase()}`;
      if (this.#snapshot.rawModels.some((m) => m.modelId === candidate)) {
        return candidate;
      }
    }
    return model;
  }

  toResolvedModelInfo(provider: string, model: string): LlmResolvedModelInfo {
    this.#syncPolicy();
    const policy = this.#getPolicy();
    const entries = this.#snapshot?.entries ?? [];
    const family = entries.find((e) => e.id === model);
    if (family) {
      const efforts = [...family.effortToRawModelId.keys()].map((slug) => ({
        id: ReasoningEffortId(slug),
        name: EFFORT_LABELS[slug].name,
        description: EFFORT_LABELS[slug].description,
      }));
      return {
        provider,
        id: family.id,
        name: family.name,
        ...(family.description ? { description: family.description } : {}),
        inputModalities: ['text', 'image'] as const,
        systemPromptUpdate: 'in-history' as const,
        context: { contextWindow: family.contextWindow },
        ...(efforts.length > 0
          ? {
              reasoning: {
                efforts,
                ...(family.defaultEffort
                  ? { defaultEffort: ReasoningEffortId(family.defaultEffort) }
                  : {}),
              },
            }
          : {}),
      };
    }

    // Raw model ID passed directly (e.g. `gemini-4-carbon-medium` in subagent config)
    const raw = this.#snapshot?.rawModels.find((m) => m.modelId === model);
    const absolute = policy.models.find((rule) => rule.id === familyIdOf(model))?.contextWindow;
    const rawWindow =
      this.#contextWindows.get(model) ??
      this.#contextWindows.get(familyIdOf(model)) ??
      defaultContextWindowForModel(model, 0);
    return {
      provider,
      id: model,
      name: raw?.name ?? model,
      ...(raw?.description ? { description: raw.description } : {}),
      inputModalities: ['text', 'image'] as const,
      systemPromptUpdate: 'in-history' as const,
      context: {
        contextWindow: absolute ?? clampEffectiveContextWindow(rawWindow, policy.maxContextWindow),
      },
    };
  }

  /** Families DSH may pick: the `models[]` whitelist in its order, or every family when it is empty. */
  #listedEntries(): readonly CatalogModelEntry[] {
    const entries = this.#snapshot?.entries ?? [];
    const { models } = this.#getPolicy();
    if (models.length === 0) return entries;
    const byId = new Map(entries.map((entry) => [entry.id, entry]));
    return models.flatMap((rule) => {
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
  ): AcpAvailableModel[] {
    const merged = [...rawModels];
    const advertised = new Set(rawModels.map((m) => m.modelId));
    for (const rule of this.#getPolicy().models) {
      const familyPresent = rawModels.some((m) => familyIdOf(m.modelId) === rule.id);
      const known = previous?.entries.find((entry) => entry.id === rule.id);
      if (!known || !previous) {
        if (!familyPresent) {
          this.#logger?.warn(`catalog: models[] lists '${rule.id}', which agy has not advertised`);
        }
        continue;
      }
      const rawIds = new Set([known.id, ...known.effortToRawModelId.values()]);
      const missing = previous.rawModels.filter((m) => rawIds.has(m.modelId) && !advertised.has(m.modelId));
      if (missing.length === 0) continue;
      merged.push(...missing);
      this.#logger?.warn(
        familyPresent
          ? `catalog: models[] family '${rule.id}' came back with fewer reasoning levels in this agy catalog probe; kept from the previous catalog: ${missing.map((m) => m.modelId).join(', ')}`
          : `catalog: models[] family '${rule.id}' is missing from this agy catalog probe; kept from the previous catalog`,
      );
    }
    return merged;
  }

  /** Entries under the current policy and observed windows; remembers the policy applied and warns once per ignored row default. */
  #entriesFor(rawModels: readonly AcpAvailableModel[]): CatalogModelEntry[] {
    const policy = this.#getPolicy();
    this.#policySignature = JSON.stringify(policy);
    const entries = buildCatalogEntries(rawModels, policy, this.#contextWindows);
    for (const entry of entries) {
      if (entry.effortToRawModelId.size === 0) continue;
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

  #rebuild(): void {
    if (!this.#snapshot) return;
    this.#snapshot = { ...this.#snapshot, entries: this.#entriesFor(this.#snapshot.rawModels) };
  }

  /** Apply a policy that changed since the entries were built (a volatile config edit). */
  #syncPolicy(): void {
    if (!this.#snapshot || JSON.stringify(this.#getPolicy()) === this.#policySignature) return;
    this.#rebuild();
  }

  /** True when the exposed catalog or tier differs from the last announcement, which then goes out. */
  #publish(): boolean {
    const signature = JSON.stringify({
      tier: this.#snapshot?.tier?.name,
      models: this.#listedEntries().map((entry) => [
        entry.id,
        entry.name,
        entry.description ?? null,
        entry.contextWindow,
        entry.defaultEffort ?? null,
        ...entry.effortToRawModelId.keys(),
      ]),
    });
    if (signature === this.#exposed) return false;
    this.#exposed = signature;
    this.#onChange?.();
    return true;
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
        entries: this.#entriesFor(parsed.rawModels),
      };
    } catch (error) {
      // Pinned families rely on this cache: losing it must be visible.
      this.#logger?.warn(
        `catalog: cache ${this.#cacheFilePath} is unreadable (${error instanceof Error ? error.message : String(error)}); starting without a previous catalog`,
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
        `catalog: could not write cache ${this.#cacheFilePath}: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
  }
}
