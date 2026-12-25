import fs from 'node:fs';
import path from 'node:path';
import { resolveDefaultAgyStateDir } from './agy-paths.js';
import type { AgyLogger } from './logging.js';

const DAY_MS = 86_400_000;
/** Above this size the FTS-backed summaries index is dropped and rebuilt by `agy` on next start. */
export const SUMMARIES_DB_MAX_BYTES = 2 * 1024 * 1024;
/** Age-based sweeps run at most this often, however often hosts start. */
const MIN_SWEEP_INTERVAL_MS = 60 * 60 * 1000;
/** SQLite side files `agy` may leave next to a trajectory database. */
const DB_SIDE_FILES = ['', '-wal', '-shm', '-journal'] as const;

export interface GcSummary {
  /** Files and directories removed. */
  removed: number;
  /** Bytes they occupied. */
  bytes: number;
}

const nothingRemoved = (): GcSummary => ({ removed: 0, bytes: 0 });

function addSummary(total: GcSummary, part: GcSummary): void {
  total.removed += part.removed;
  total.bytes += part.bytes;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${bytes} B`;
}

/** Modification time; a file that cannot be stat'ed right now is never considered expired. */
function mtimeOf(file: string): number {
  try {
    return fs.statSync(file).mtimeMs;
  } catch {
    return Number.POSITIVE_INFINITY;
  }
}

/**
 * File-system cleanup for the plugin-owned AGY data directory. Official `agy conversations
 * clean` cannot target an isolated `--gemini-dir` and misses `brain/`, so the plugin owns the
 * whole lifecycle of the files it causes `agy` to write.
 *
 * Hard red line: nothing is ever deleted unless the state directory is an isolated one. The
 * user's own `~/.gemini/antigravity-cli` is read by the adapter but never written or cleaned.
 * Every failure is reported and swallowed: cleanup must never break a turn.
 */
export class AgyStorageGc {
  readonly #stateDir: string;
  readonly #getRetentionDays: () => number;
  readonly #logger: AgyLogger;
  #warnedDisabled = false;
  #lastSweepAt = 0;
  #sessionsDeletedSinceSummariesCheck = 0;

  constructor(opts: { stateDir: string; getRetentionDays: () => number; logger: AgyLogger }) {
    this.#stateDir = path.resolve(opts.stateDir);
    this.#getRetentionDays = opts.getRetentionDays;
    this.#logger = opts.logger;
  }

  /** Automatic deletion is confined to a directory other than the user's own `agy` data. */
  get enabled(): boolean {
    return this.#stateDir !== resolveDefaultAgyStateDir();
  }

  /** Delete every on-disk trace of closed ACP sessions: db (+side files), brain, annotations. */
  async deleteSessionFiles(sessionIds: readonly string[]): Promise<GcSummary> {
    if (sessionIds.length === 0 || !this.#guard()) return nothingRemoved();
    return this.#run(async () => {
      const total = nothingRemoved();
      for (const sessionId of sessionIds) {
        for (const suffix of DB_SIDE_FILES) {
          addSummary(total, await this.#remove(this.#path('conversations', `${sessionId}.db${suffix}`)));
        }
        addSummary(total, await this.#remove(this.#path('brain', sessionId)));
        addSummary(total, await this.#removeMatching(this.#path('annotations'), (name) => name.startsWith(`${sessionId}.`)));
      }
      if (total.removed > 0) {
        this.#sessionsDeletedSinceSummariesCheck += sessionIds.length;
        this.#logger.info(`storage gc: removed files of ${sessionIds.length} closed session(s) (${formatBytes(total.bytes)})`);
      }
      return total;
    });
  }

  /**
   * Age-based backstop over sessions closed without cleanup, `log/acp-*.log` and
   * `implicit/*.pb` older than the retention window; sessions in `activeSessionIds` are never
   * touched. Runs at most once per hour unless `force` is set.
   */
  async sweepAged(activeSessionIds: ReadonlySet<string>, opts: { now?: number; force?: boolean } = {}): Promise<GcSummary> {
    const retentionDays = this.#getRetentionDays();
    if (retentionDays <= 0 || !this.#guard()) return nothingRemoved();
    const now = opts.now ?? Date.now();
    if (!opts.force && now - this.#lastSweepAt < MIN_SWEEP_INTERVAL_MS) return nothingRemoved();
    this.#lastSweepAt = now;

    return this.#run(async () => {
      const cutoff = now - retentionDays * DAY_MS;
      const isExpired = (file: string) => mtimeOf(file) < cutoff;
      const total = nothingRemoved();

      const conversations = this.#path('conversations');
      const expiredSessionIds = new Set<string>();
      for (const name of await this.#readdir(conversations)) {
        const match = /^([^.]+)\.db(?:-wal|-shm|-journal)?$/.exec(name);
        if (match && !activeSessionIds.has(match[1]!) && isExpired(path.join(conversations, name))) {
          expiredSessionIds.add(match[1]!);
        }
      }
      // Sessions whose database is already gone but whose brain directory lingers on.
      const brain = this.#path('brain');
      for (const name of await this.#readdir(brain)) {
        if (!activeSessionIds.has(name) && isExpired(path.join(brain, name))) expiredSessionIds.add(name);
      }
      for (const sessionId of expiredSessionIds) {
        for (const suffix of DB_SIDE_FILES) {
          addSummary(total, await this.#remove(path.join(conversations, `${sessionId}.db${suffix}`)));
        }
        addSummary(total, await this.#remove(path.join(brain, sessionId)));
        addSummary(total, await this.#removeMatching(this.#path('annotations'), (entry) => entry.startsWith(`${sessionId}.`)));
      }
      this.#sessionsDeletedSinceSummariesCheck += expiredSessionIds.size;

      const shared: ReadonlyArray<readonly [string, RegExp]> = [
        ['log', /^acp-.*\.log$/],
        ['implicit', /\.pb$/],
      ];
      for (const [subdir, pattern] of shared) {
        const dir = this.#path(subdir);
        for (const name of await this.#readdir(dir)) {
          if (pattern.test(name) && isExpired(path.join(dir, name))) {
            addSummary(total, await this.#remove(path.join(dir, name)));
          }
        }
      }
      if (total.removed > 0) {
        this.#logger.info(
          `storage gc: age sweep (${retentionDays}d) removed ${total.removed} item(s) (${formatBytes(total.bytes)}) from ${expiredSessionIds.size} session(s), logs and implicit state`,
        );
      }
      return total;
    });
  }

  /**
   * Drop `conversation_summaries.db*` once no session and no host is left, either because
   * sessions were deleted since the last check (stale rows) or because the FTS index has grown
   * past `SUMMARIES_DB_MAX_BYTES`. `agy` rebuilds it on next start.
   */
  async deleteSummariesIfStale(): Promise<GcSummary> {
    if (!this.#guard()) return nothingRemoved();
    return this.#run(async () => {
      const dbPath = this.#path('conversation_summaries.db');
      const size = (await this.#sizeOf(dbPath)) ?? 0;
      const isBloated = size > SUMMARIES_DB_MAX_BYTES;
      if (this.#sessionsDeletedSinceSummariesCheck === 0 && !isBloated) return nothingRemoved();
      const total = nothingRemoved();
      for (const suffix of DB_SIDE_FILES) {
        addSummary(total, await this.#remove(`${dbPath}${suffix}`));
      }
      this.#sessionsDeletedSinceSummariesCheck = 0;
      this.#logger.info(
        `storage gc: removed conversation_summaries.db (${isBloated ? `${formatBytes(size)} exceeds ${formatBytes(SUMMARIES_DB_MAX_BYTES)}` : 'stale after session cleanup'})`,
      );
      return total;
    });
  }

  #path(...segments: string[]): string {
    return path.join(this.#stateDir, ...segments);
  }

  /** False (with a one-time warning) when the state directory is the user's own `agy` data. */
  #guard(): boolean {
    if (this.enabled) return true;
    if (!this.#warnedDisabled) {
      this.#warnedDisabled = true;
      this.#logger.warn(
        `storage gc: refusing to delete anything under ${this.#stateDir}: automatic cleanup only runs inside the plugin-owned isolated data directory`,
      );
    }
    return false;
  }

  async #run(cleanup: () => Promise<GcSummary>): Promise<GcSummary> {
    try {
      return await cleanup();
    } catch (error) {
      this.#logger.warn(`storage gc: cleanup failed: ${error instanceof Error ? error.message : String(error)}`);
      return nothingRemoved();
    }
  }

  async #readdir(dir: string): Promise<string[]> {
    try {
      return await fs.promises.readdir(dir);
    } catch (error) {
      if (error instanceof Error && 'code' in error && error.code === 'ENOENT') return [];
      throw error;
    }
  }

  /** Bytes a file or directory tree occupies; undefined when the path does not exist. */
  async #sizeOf(target: string): Promise<number | undefined> {
    const stat = await fs.promises.lstat(target).catch(() => undefined);
    if (!stat) return undefined;
    if (!stat.isDirectory()) return stat.size;
    const entries = await this.#readdir(target);
    const sizes = await Promise.all(entries.map((entry) => this.#sizeOf(path.join(target, entry))));
    return sizes.reduce<number>((sum, size) => sum + (size ?? 0), 0);
  }

  /** Remove one file or directory tree, reporting its former size (nothing when absent). */
  async #remove(target: string): Promise<GcSummary> {
    const bytes = await this.#sizeOf(target);
    if (bytes === undefined) return nothingRemoved();
    try {
      await fs.promises.rm(target, { recursive: true, force: true });
    } catch (error) {
      this.#logger.warn(`storage gc: could not remove ${target}: ${error instanceof Error ? error.message : String(error)}`);
      return nothingRemoved();
    }
    return { removed: 1, bytes };
  }

  async #removeMatching(dir: string, matches: (name: string) => boolean): Promise<GcSummary> {
    const total = nothingRemoved();
    for (const name of await this.#readdir(dir)) {
      if (matches(name)) addSummary(total, await this.#remove(path.join(dir, name)));
    }
    return total;
  }
}
