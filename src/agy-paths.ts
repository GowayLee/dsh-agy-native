import os from 'node:os';
import path from 'node:path';

/** agy's own subdirectory inside a `--gemini-dir` root (and under `~/.gemini` by default). */
export const AGY_STATE_DIRNAME = 'antigravity-cli';

export interface AgyStateDirOptions {
  /** Plugin-owned `--gemini-dir` root; when set, `agy` never touches `~/.gemini`. */
  geminiDir?: string;
  env?: NodeJS.ProcessEnv;
  homeDir?: string;
}

/**
 * Single resolver for every on-disk `agy` location this plugin touches. It mirrors exactly
 * where `agy acp` writes: `<geminiDir>/antigravity-cli` under `--gemini-dir`, otherwise
 * `$AGY_STATE_DIR` (offline tests only) or `~/.gemini/antigravity-cli`.
 */
export function resolveAgyStateDir(opts: AgyStateDirOptions = {}): string {
  if (opts.geminiDir) return path.join(path.resolve(opts.geminiDir), AGY_STATE_DIRNAME);
  const override = (opts.env ?? process.env).AGY_STATE_DIR?.trim();
  if (override) return path.resolve(override);
  return resolveDefaultAgyStateDir(opts.homeDir);
}

/** The user's own `agy` CLI data directory: this plugin never writes to or cleans it. */
export function resolveDefaultAgyStateDir(homeDir: string = os.homedir()): string {
  return path.join(homeDir, '.gemini', AGY_STATE_DIRNAME);
}

/** SQLite trajectory database `agy` writes for one ACP session. */
export function resolveAgyConversationDbPath(
  sessionId: string,
  opts: AgyStateDirOptions = {},
): string {
  return path.join(resolveAgyStateDir(opts), 'conversations', `${sessionId}.db`);
}
