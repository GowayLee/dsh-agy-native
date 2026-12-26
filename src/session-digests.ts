import fs from 'node:fs';
import path from 'node:path';
import { type AgyLogger, noopLogger } from './logging.js';

/**
 * `acpSessionId -> historyPrefixDigest` of the last step each conversation session synced.
 * agy's trajectory always holds everything up to that step, so a replay anchor carrying an
 * older digest means DSH rewound in place and the trajectory is ahead of the history: resuming
 * it would hand the model turns the user discarded. Persisted (tmp + rename) so the check
 * survives idle reclaim and restarts; in memory only without a file path.
 */
export class SessionDigestIndex {
  readonly #filePath?: string;
  readonly #logger: AgyLogger;
  readonly #digests = new Map<string, string>();

  constructor(opts: { filePath?: string; logger?: AgyLogger } = {}) {
    this.#filePath = opts.filePath;
    this.#logger = opts.logger ?? noopLogger;
    this.#load();
  }

  get(acpSessionId: string): string | undefined {
    return this.#digests.get(acpSessionId);
  }

  set(acpSessionId: string, digest: string): void {
    if (this.#digests.get(acpSessionId) === digest) return;
    this.#digests.set(acpSessionId, digest);
    this.#save();
  }

  delete(acpSessionIds: Iterable<string>): void {
    let changed = false;
    for (const id of acpSessionIds) changed = this.#digests.delete(id) || changed;
    if (changed) this.#save();
  }

  #load(): void {
    if (!this.#filePath || !fs.existsSync(this.#filePath)) return;
    try {
      const parsed = JSON.parse(fs.readFileSync(this.#filePath, 'utf8')) as Record<string, unknown>;
      for (const [id, digest] of Object.entries(parsed)) {
        if (typeof digest === 'string') this.#digests.set(id, digest);
      }
    } catch (error) {
      // Without the index every resume is still checked against the in-memory digest; a
      // restart then trusts replay anchors as before, so say so.
      this.#logger.warn(
        `session digest index ${this.#filePath} is unreadable (${error instanceof Error ? error.message : String(error)}); starting empty`,
      );
    }
  }

  #save(): void {
    if (!this.#filePath) return;
    try {
      fs.mkdirSync(path.dirname(this.#filePath), { recursive: true });
      const tmpPath = `${this.#filePath}.${process.pid}.tmp`;
      fs.writeFileSync(tmpPath, JSON.stringify(Object.fromEntries(this.#digests)), 'utf8');
      fs.renameSync(tmpPath, this.#filePath);
    } catch (error) {
      this.#logger.warn(
        `could not persist session digest index ${this.#filePath}: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
  }
}
