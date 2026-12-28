import fs from 'node:fs';
import path from 'node:path';
import { resolveDefaultAgyStateDir } from './agy-paths.js';
import { errorMessage, type AgyLogger } from './logging.js';

const DAY_MS = 86_400_000;
/** Above this size the FTS-backed summaries index is dropped and rebuilt by `agy` on next start. */
export const SUMMARIES_DB_MAX_BYTES = 2 * 1024 * 1024;
/** Age-based sweeps run at most this often, however often hosts start. */
const MIN_SWEEP_INTERVAL_MS = 60 * 60 * 1000;
/** A SQLite database file and the side files `agy` may leave next to it. */
const DB_FILE_SUFFIXES = ['', '-wal', '-shm', '-journal'] as const;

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

/** Modification time in ms; undefined when the path cannot be stat'ed right now. */
function mtimeOf(file: string): number | undefined {
  try {
    return fs.statSync(file).mtimeMs;
  } catch {
    return undefined;
  }
}

/** ENOENT (the path is already gone) yields `undefined`; any other failure throws so `#run` reports it. */
async function allowEnoent<T>(operation: () => Promise<T>): Promise<T | undefined> {
  try {
    return await operation();
  } catch (error) {
    if (error instanceof Error && 'code' in error && error.code === 'ENOENT') return undefined;
    throw error;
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
  readonly #onSessionsRemoved?: (sessionIds: readonly string[]) => void;
  #warnedDisabled = false;
  #lastSweepAt = 0;
  #sessionsDeletedSinceSummariesCheck = 0;

  constructor(opts: {
    stateDir: string;
    getRetentionDays: () => number;
    logger: AgyLogger;
    /** Sessions whose files are gone; per-session bookkeeping elsewhere should forget them. */
    onSessionsRemoved?: (sessionIds: readonly string[]) => void;
  }) {
    this.#stateDir = path.resolve(opts.stateDir);
    this.#getRetentionDays = opts.getRetentionDays;
    this.#logger = opts.logger;
    this.#onSessionsRemoved = opts.onSessionsRemoved;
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
      let removedSessions = 0;
      for (const sessionId of sessionIds) {
        const removedBefore = total.removed;
        for (const suffix of DB_FILE_SUFFIXES) {
          addSummary(total, await this.#remove(this.#path('conversations', `${sessionId}.db${suffix}`)));
        }
        addSummary(total, await this.#remove(this.#path('brain', sessionId)));
        addSummary(total, await this.#removeMatching(this.#path('annotations'), (name) => name.startsWith(`${sessionId}.`)));
        if (total.removed > removedBefore) removedSessions++;
      }
      if (removedSessions > 0) {
        this.#sessionsDeletedSinceSummariesCheck += removedSessions;
        this.#logger.info(`storage gc: removed files of ${removedSessions} closed session(s) (${formatBytes(total.bytes)})`);
      }
      this.#onSessionsRemoved?.(sessionIds);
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
      const isExpiredFile = (file: string) => {
        const mtimeMs = mtimeOf(file);
        return mtimeMs !== undefined && mtimeMs < cutoff;
      };
      const total = nothingRemoved();

      // A session is only as old as its newest file: SQLite in WAL mode touches `-wal` while
      // `.db` stays old, and appending deeper under brain/<id>/ does not update the directory's
      // own mtime on Linux. Sessions are judged by their database files; brain/<id>/ without
      // any database left is an orphan judged by its newest file.
      const conversations = this.#path('conversations');
      const latestMtimeBySession = new Map<string, number>();
      for (const name of await this.#readdir(conversations)) {
        const match = /^([^.]+)\.db(?:-wal|-shm|-journal)?$/.exec(name);
        if (!match) continue;
        const sessionId = match[1]!;
        const mtimeMs = mtimeOf(path.join(conversations, name));
        if (mtimeMs !== undefined) {
          latestMtimeBySession.set(sessionId, Math.max(latestMtimeBySession.get(sessionId) ?? 0, mtimeMs));
        }
      }
      const brain = this.#path('brain');
      for (const name of await this.#readdir(brain)) {
        if (!latestMtimeBySession.has(name)) {
          latestMtimeBySession.set(name, await this.#newestMtime(path.join(brain, name)));
        }
      }
      const expiredSessionIds = [...latestMtimeBySession]
        .filter(([sessionId, mtimeMs]) => !activeSessionIds.has(sessionId) && mtimeMs < cutoff)
        .map(([sessionId]) => sessionId);
      for (const sessionId of expiredSessionIds) {
        for (const suffix of DB_FILE_SUFFIXES) {
          addSummary(total, await this.#remove(path.join(conversations, `${sessionId}.db${suffix}`)));
        }
        addSummary(total, await this.#remove(path.join(brain, sessionId)));
        addSummary(total, await this.#removeMatching(this.#path('annotations'), (entry) => entry.startsWith(`${sessionId}.`)));
      }
      this.#sessionsDeletedSinceSummariesCheck += expiredSessionIds.length;
      if (expiredSessionIds.length > 0) this.#onSessionsRemoved?.(expiredSessionIds);

      const shared: ReadonlyArray<readonly [string, RegExp]> = [
        ['log', /^acp-.*\.log$/],
        ['implicit', /\.pb$/],
      ];
      for (const [subdir, pattern] of shared) {
        const dir = this.#path(subdir);
        for (const name of await this.#readdir(dir)) {
          if (pattern.test(name) && isExpiredFile(path.join(dir, name))) {
            addSummary(total, await this.#remove(path.join(dir, name)));
          }
        }
      }
      if (total.removed > 0) {
        this.#logger.info(
          `storage gc: age sweep (${retentionDays}d) removed ${total.removed} item(s) (${formatBytes(total.bytes)}) from ${expiredSessionIds.length} session(s), logs and implicit state`,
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
      for (const suffix of DB_FILE_SUFFIXES) {
        addSummary(total, await this.#remove(`${dbPath}${suffix}`));
      }
      this.#sessionsDeletedSinceSummariesCheck = 0;
      if (total.removed > 0) {
        this.#logger.info(
          `storage gc: removed conversation_summaries.db (${isBloated ? `${formatBytes(size)} exceeds ${formatBytes(SUMMARIES_DB_MAX_BYTES)}` : 'stale after session cleanup'})`,
        );
      }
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
      this.#logger.warn(`storage gc: cleanup failed: ${errorMessage(error)}`);
      return nothingRemoved();
    }
  }

  async #readdir(dir: string): Promise<string[]> {
    return (await allowEnoent(() => fs.promises.readdir(dir))) ?? [];
  }

  /** Bytes a file or directory tree occupies; undefined when the path does not exist. */
  async #sizeOf(target: string): Promise<number | undefined> {
    const stat = await allowEnoent(() => fs.promises.lstat(target));
    if (!stat) return undefined;
    if (!stat.isDirectory()) return stat.size;
    const entries = await this.#readdir(target);
    const sizes = await Promise.all(entries.map((entry) => this.#sizeOf(path.join(target, entry))));
    return sizes.reduce<number>((sum, size) => sum + (size ?? 0), 0);
  }

  /** Newest modification time in a directory tree (the directory itself included); 0 when the path does not exist. */
  async #newestMtime(target: string): Promise<number> {
    const stat = await allowEnoent(() => fs.promises.stat(target));
    if (!stat) return 0;
    if (!stat.isDirectory()) return stat.mtimeMs;
    const newest = await Promise.all(
      (await this.#readdir(target)).map((entry) => this.#newestMtime(path.join(target, entry))),
    );
    return Math.max(stat.mtimeMs, ...newest);
  }

  /** Remove one file or directory tree, reporting its former size (nothing when absent). */
  async #remove(target: string): Promise<GcSummary> {
    const bytes = await this.#sizeOf(target);
    if (bytes === undefined) return nothingRemoved();
    try {
      await fs.promises.rm(target, { recursive: true, force: true });
    } catch (error) {
      this.#logger.warn(`storage gc: could not remove ${target}: ${errorMessage(error)}`);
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
