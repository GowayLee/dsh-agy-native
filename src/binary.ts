import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

/**
 * Environment variables stripped before spawning `agy` so it never silently
 * falls back from Google AI Pro/Ultra subscription OAuth to pay-per-token API keys.
 */
export const STRIPPED_AUTH_ENV_KEYS = [
  'GEMINI_API_KEY',
  'GOOGLE_API_KEY',
  'AGY_ADC_AUTH',
  'DSH_AGY_LOCAL_KEY',
] as const;

function expandTilde(input: string): string {
  if (input === '~') return os.homedir();
  if (input.startsWith('~/') || input.startsWith('~\\')) {
    return path.join(os.homedir(), input.slice(2));
  }
  return input;
}

function isExecutableFile(candidate: string): boolean {
  try {
    const stat = fs.statSync(candidate);
    if (!stat.isFile()) return false;
    if (process.platform === 'win32') return true;
    fs.accessSync(candidate, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function searchPathForBinary(names: readonly string[], envPath = process.env.PATH ?? ''): string | undefined {
  const dirs = envPath.split(path.delimiter).filter(Boolean);
  for (const dir of dirs) {
    for (const name of names) {
      const candidate = path.join(dir, name);
      if (isExecutableFile(candidate)) return candidate;
    }
  }
  return undefined;
}

/**
 * Discover the official local `agy` executable without invoking any unofficial endpoints.
 */
export function resolveAgyBinary(explicitPath?: string, env: NodeJS.ProcessEnv = process.env): string {
  const configured = explicitPath?.trim() || env.AGY_BIN?.trim();
  if (configured) {
    const resolved = path.resolve(expandTilde(configured));
    if (!isExecutableFile(resolved)) {
      throw new Error(
        `dsh-agy-native: configured Antigravity CLI binary was not found or is not executable: ${resolved}`,
      );
    }
    return resolved;
  }

  const home = os.homedir();
  const exeNames = process.platform === 'win32' ? ['agy.exe', 'agy.cmd', 'agy'] : ['agy'];

  const wellKnownCandidates: string[] = [
    ...exeNames.map((n) => path.join(home, '.local', 'bin', n)),
    ...exeNames.map((n) => path.join(home, '.antigravity', 'bin', n)),
  ];

  if (process.platform === 'darwin') {
    wellKnownCandidates.push(
      '/Applications/Antigravity.app/Contents/Resources/app/bin/agy',
      path.join(home, 'Applications', 'Antigravity.app', 'Contents', 'Resources', 'app', 'bin', 'agy'),
      '/opt/homebrew/bin/agy',
      '/usr/local/bin/agy',
    );
  } else if (process.platform === 'linux') {
    wellKnownCandidates.push('/usr/local/bin/agy', '/usr/bin/agy');
  } else if (process.platform === 'win32') {
    const localAppData = env.LOCALAPPDATA ?? path.join(home, 'AppData', 'Local');
    wellKnownCandidates.push(
      path.join(localAppData, 'Programs', 'Antigravity', 'bin', 'agy.cmd'),
      path.join(localAppData, 'Programs', 'Antigravity', 'bin', 'agy.exe'),
    );
  }

  for (const candidate of wellKnownCandidates) {
    if (isExecutableFile(candidate)) return candidate;
  }

  const fromPath = searchPathForBinary(exeNames, env.PATH);
  if (fromPath) return fromPath;

  throw new Error(
    'dsh-agy-native: official `agy` CLI executable not found. Install Antigravity CLI (`~/.local/bin/agy`) and sign in with `agy login`, or set `agyPath` in plugin settings.',
  );
}

/**
 * Build a sanitized child environment for `agy acp --stdio` that guarantees
 * subscription OAuth credentials are used rather than ambient API keys.
 * It also pins `AGY_CLI_DISABLE_AUTO_UPDATE=true`: agy's background auto-updater
 * renames the running binary out from under a long-lived `agy acp` host, after which
 * every new worker fails with `-32603 fork/exec`. Correctness must not depend on the
 * user's shell or systemd environment carrying that switch.
 */
export function createSanitizedAgyEnv(baseEnv: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...baseEnv };
  for (const key of STRIPPED_AUTH_ENV_KEYS) {
    delete env[key];
  }
  env.AGY_CLI_DISABLE_AUTO_UPDATE = 'true';
  return env;
}

/**
 * Stable identity of the `agy` binary on disk (real path + inode + mtime + size).
 * Capability probes are keyed by it, so an in-place upgrade that overwrites the same
 * path invalidates the cached answer instead of serving the previous binary's flags.
 */
export function agyFileIdentity(agyPath: string): string {
  try {
    const real = fs.realpathSync(agyPath);
    const stat = fs.statSync(real);
    return `${real}:${stat.ino}:${Math.trunc(stat.mtimeMs)}:${stat.size}`;
  } catch {
    return agyPath;
  }
}

const acpSessionWorkers = new Map<string, Promise<boolean>>();

/** Older ACP binaries may not implement per-session HTTP MCP workers. */
export function supportsProcessPerSession(agyPath: string): Promise<boolean> {
  const key = agyFileIdentity(agyPath);
  const cached = acpSessionWorkers.get(key);
  if (cached) return cached;
  const supported = execFileAsync(agyPath, ['acp', '--help'], {
    env: createSanitizedAgyEnv(),
    timeout: 4000,
  }).then(
    ({ stdout, stderr }) => /^\s*--process-per-session(?:\s|$)/m.test(stdout + '\n' + stderr),
    (err: NodeJS.ErrnoException & { killed?: boolean; signal?: NodeJS.Signals | null }) => {
      if (err?.killed || err?.signal) {
        acpSessionWorkers.delete(key);
      }
      return false;
    },
  );
  acpSessionWorkers.set(key, supported);
  return supported;
}

/**
 * Why a running `agy acp --process-per-session` host can no longer spawn new workers,
 * or `undefined` when it still can. Linux only: the host re-execs its own executable
 * path for every new session, so compare `/proc/<pid>/exe` with the binary on disk.
 * Stale means the two differ *and* the running image is clearly an older incarnation of
 * the on-disk file (same basename: agy's auto-updater renames it to `agy.<ts>.old
 * (deleted)`; versioned symlinks keep the name `agy`). An unrelated executable (an
 * interpreter running a script) is reported as unknown rather than stale; process exit
 * is `alive`'s job.
 */
export function hostExeMismatch(
  host: { pid: number; agyPath: string },
  platform: NodeJS.Platform = process.platform,
): string | undefined {
  if (platform !== 'linux') return undefined;
  let running: string;
  let onDisk: string;
  try {
    running = fs.readlinkSync(`/proc/${host.pid}/exe`);
    onDisk = fs.realpathSync(host.agyPath);
  } catch {
    return undefined;
  }
  if (running === onDisk) return undefined;
  if (!path.basename(running).startsWith(path.basename(onDisk))) return undefined;
  return `host exe ${running} no longer matches on-disk ${onDisk}`;
}

/**
 * Whether an `session/new` rejection means the host could not fork/exec a worker
 * (stale or missing host binary). Only this -32603 flavour is worth one retry on a
 * fresh host; configuration failures such as `language server failed to start` are not.
 */
export function isStaleHostSpawnError(error: unknown): boolean {
  const code = (error as { code?: unknown } | undefined)?.code;
  const message = error instanceof Error ? error.message : String(error ?? '');
  return code === -32603 && /fork\/exec|starting worker/i.test(message);
}
