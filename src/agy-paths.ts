import os from 'node:os';
import path from 'node:path';

/**
 * Single resolver for every on-disk `agy` location this plugin reads.
 *
 * Wave 1 keeps upstream's default (`~/.gemini/antigravity-cli`) so behaviour is
 * unchanged; Wave 2 switches the default to an isolated directory by editing only
 * this module. `AGY_STATE_DIR` is the offline-test override.
 */
export function resolveAgyStateDir(
  env: NodeJS.ProcessEnv = process.env,
  homeDir: string = os.homedir(),
): string {
  const override = env.AGY_STATE_DIR?.trim();
  if (override) return path.resolve(override);
  return path.join(homeDir, '.gemini', 'antigravity-cli');
}

/** SQLite trajectory database `agy` writes for one ACP session. */
export function resolveAgyConversationDbPath(
  sessionId: string,
  env: NodeJS.ProcessEnv = process.env,
  homeDir?: string,
): string {
  return path.join(resolveAgyStateDir(env, homeDir), 'conversations', `${sessionId}.db`);
}
