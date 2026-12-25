// Wave 2 storage regressions: `--gemini-dir` isolation, file-system cleanup of the plugin-owned
// data directory, the "never hydrate a non-empty database" guard, the first-turn byte budget,
// small-budget output truncation and the session/resume recovery path. Everything runs offline
// against the fake `agy` (test/fixtures/fake-agy.mjs) inside temporary directories; the user's
// real `~/.gemini` is never read or written.
import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';

import {
  AGY_STATE_DIRNAME,
  AcpWorkerClient,
  AgyAcpAdapter,
  AgyStorageGc,
  MAX_USER_INPUT_STEP_BYTES,
  SUMMARIES_DB_MAX_BYTES,
  buildInitialTurnPromptParts,
  convertDshMessagesToAgySteps,
  fitPromptPartsToStepBudget,
  hydrateAgyConversationDb,
  resolveAgyConversationDbPath,
  resolveAgyStateDir,
  resolveDefaultAgyStateDir,
  resolveAgyAcpConfig,
  truncateToolOutputUtf8,
} from '../dist/core.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FAKE_AGY_PATH = path.join(__dirname, 'fixtures', 'fake-agy.mjs');
fs.chmodSync(FAKE_AGY_PATH, 0o755);

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
/** Poll `condition` until it holds; fails loudly instead of sleeping a guessed interval. */
async function waitFor(condition, { timeoutMs = 5000, intervalMs = 10 } = {}) {
  const deadline = Date.now() + timeoutMs;
  while (!(await condition())) {
    if (Date.now() > deadline) throw new Error('waitFor: condition not met in time');
    await sleep(intervalMs);
  }
}
const isAlive = pid => {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
};
const nextMacrotask = () => new Promise(resolve => setImmediate(resolve));
const user = (text, id = 'u') => ({ id, role: 'user', content: [{ type: 'text', text }], source: { kind: 'user' } });
const finishOf = chunks => chunks.find(c => c.type === 'finish');
const textOf = chunks => chunks.find(c => c.type === 'block-end' && c.block.type === 'text')?.block.text ?? '';
const acpSessionOf = chunks => finishOf(chunks).replayState.response.acpSessionId;
const occurrences = (text, token) => text.split(token).length - 1;
async function collectChunks(iterable) {
  const chunks = [];
  for await (const chunk of iterable) chunks.push(chunk);
  return chunks;
}
function assistantFrom(chunks, id = 'a') {
  return {
    id,
    role: 'assistant',
    content: chunks.filter(c => c.type === 'block-end').map(c => c.block),
    source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: finishOf(chunks).replayState },
  };
}
const listDir = dir => (fs.existsSync(dir) ? fs.readdirSync(dir).sort() : []);

/**
 * A plugin-owned `--gemini-dir` root (so cleanup is enabled and nothing lands in `~/.gemini`),
 * a fake-agy working directory with `catalog.json` + `rpc.log`, and a capturing logger.
 */
function fixture(t, { transportIdleGraceMs, idleTtlMs, catalogCache = false } = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-storage-'));
  fs.writeFileSync(path.join(dir, 'catalog.json'), JSON.stringify([{ modelId: 'gemini-4-carbon', name: 'Carbon' }]));
  if (catalogCache) {
    // A cached catalog snapshot spares the probe session, so cleanup counts come from the test's own sessions.
    fs.mkdirSync(path.join(dir, 'catalog-cache'));
    fs.writeFileSync(
      path.join(dir, 'catalog-cache', 'dsh-agy-native-catalog.json'),
      JSON.stringify({ updatedAt: Date.now(), rawModels: [{ modelId: 'gemini-4-carbon', name: 'Carbon' }] }),
    );
  }
  const geminiDir = path.join(dir, 'gemini');
  const stateDir = path.join(geminiDir, AGY_STATE_DIRNAME);
  const logs = [];
  const logger = {
    info: m => logs.push(['info', String(m)]),
    warn: m => logs.push(['warn', String(m)]),
    error: m => logs.push(['error', String(m)]),
  };
  const adapters = [];
  const makeAdapter = () => {
    const cfg = {
      ...resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, batchWindowMs: 10, workingDirectory: dir }),
      ...(idleTtlMs === undefined ? {} : { idleTtlMs }),
    };
    const adapter = new AgyAcpAdapter({
      getConfig: () => cfg,
      cacheDir: path.join(dir, 'catalog-cache'),
      logger,
      transportIdleGraceMs,
      geminiDir,
    });
    adapters.push(adapter);
    return adapter;
  };
  t.after(async () => {
    for (const adapter of adapters) await adapter.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  const adapter = makeAdapter();
  const stream = (sessionId, messages, extra = {}) =>
    adapter.stream({ provider: 'agy-acp', model: 'gemini-4-carbon', sessionId, messages, ...extra });
  return {
    dir, geminiDir, stateDir, logs, adapter, makeAdapter, stream,
    collect: (...args) => collectChunks(stream(...args)),
    rpc: () => fs.readFileSync(path.join(dir, 'rpc.log'), 'utf8'),
    sessionsOnDisk: () => listDir(path.join(stateDir, 'conversations')).filter(name => name.endsWith('.db')).map(name => name.slice(0, -3)),
    brainOnDisk: () => listDir(path.join(stateDir, 'brain')),
  };
}

// ------------------------------------------------------------------ paths

test('resolveAgyStateDir: --gemini-dir wins, $AGY_STATE_DIR stays test-only, default is the user directory', () => {
  const home = path.join(os.tmpdir(), 'agy-home-of-test');
  const env = { AGY_STATE_DIR: '/tmp/agy-env-override' };
  assert.equal(resolveAgyStateDir({ geminiDir: '/tmp/agy-gemini', env, homeDir: home }), path.join('/tmp/agy-gemini', AGY_STATE_DIRNAME));
  assert.equal(resolveAgyStateDir({ env, homeDir: home }), '/tmp/agy-env-override');
  assert.equal(resolveAgyStateDir({ env: { AGY_STATE_DIR: '  ' }, homeDir: home }), path.join(home, '.gemini', AGY_STATE_DIRNAME));
  assert.equal(resolveDefaultAgyStateDir(home), path.join(home, '.gemini', AGY_STATE_DIRNAME));
  assert.equal(
    resolveAgyConversationDbPath('sid-1', { geminiDir: '/tmp/agy-gemini' }),
    path.join('/tmp/agy-gemini', AGY_STATE_DIRNAME, 'conversations', 'sid-1.db'),
  );
});

test('AcpWorkerClient passes --gemini-dir <abs> through to the agy host before extra args', { timeout: 10000 }, async () => {
  // The fake resolves its state dir from argv exactly like the real CLI, so a session database
  // under `<geminiDir>/antigravity-cli` proves the flag arrived; `extraArgs` still follow it.
  const geminiDir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-gemini-flag-'));
  const client = new AcpWorkerClient({ agyPath: FAKE_AGY_PATH, startupTimeoutMs: 10_000, geminiDir, extraArgs: ['--process-per-session'] });
  try {
    await client.start();
    const created = await client.createSession({});
    const dbPath = resolveAgyConversationDbPath(created.sessionId, { geminiDir });
    assert.ok(fs.existsSync(dbPath), `the host wrote its trajectory under the isolated root: ${dbPath}`);
    assert.equal(fs.existsSync(path.join(resolveDefaultAgyStateDir(), 'conversations', `${created.sessionId}.db`)), false);
    await client.closeSession(created.sessionId);
  } finally {
    await client.dispose();
    fs.rmSync(geminiDir, { recursive: true, force: true });
  }
});

// ------------------------------------------------------------------ storage gc unit level

function aged(file, ageDays) {
  const stamp = new Date(Date.now() - ageDays * 86_400_000);
  fs.utimesSync(file, stamp, stamp);
}
/** db (+wal), brain/ and annotations/ entries of one session, as the real CLI lays them out. */
function seedSessionFiles(stateDir, sessionId, { ageDays = 0 } = {}) {
  const brain = path.join(stateDir, 'brain', sessionId);
  const files = [
    path.join(stateDir, 'conversations', `${sessionId}.db`),
    path.join(stateDir, 'conversations', `${sessionId}.db-wal`),
    path.join(brain, 'summary.pb'),
    path.join(stateDir, 'annotations', `${sessionId}.pbtxt`),
  ];
  for (const file of files) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, `payload of ${sessionId}`);
    aged(file, ageDays);
  }
  return files;
}
/** Host-wide files cleaned by age alone: `log/acp-*.log` and `implicit/*.pb`. */
function seedSharedFiles(stateDir, label, { ageDays = 0 } = {}) {
  const files = [path.join(stateDir, 'log', `acp-worker-${label}.log`), path.join(stateDir, 'implicit', `${label}.pb`)];
  for (const file of files) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, `payload of ${label}`);
    aged(file, ageDays);
  }
  return files;
}

test('age sweep removes expired session files, logs and implicit state but never an active session', async t => {
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-gc-'));
  t.after(() => fs.rmSync(stateDir, { recursive: true, force: true }));
  const logs = [];
  const logger = { info: m => logs.push(String(m)), warn: m => logs.push(`warn ${m}`), error: m => logs.push(`error ${m}`) };
  let retentionDays = 7;
  const gc = new AgyStorageGc({ stateDir, getRetentionDays: () => retentionDays, logger });
  assert.equal(gc.enabled, true, 'a directory other than the user default counts as isolated');

  const [active, gone] = ['active-old', 'gone-old'].map(id => seedSessionFiles(stateDir, id, { ageDays: 8 }));
  const [fresh] = ['fresh'].map(id => seedSessionFiles(stateDir, id, { ageDays: 1 }));
  const [oldLog, oldImplicit] = seedSharedFiles(stateDir, 'old', { ageDays: 8 });
  const [freshLog, freshImplicit] = seedSharedFiles(stateDir, 'fresh', { ageDays: 1 });
  const summary = await gc.sweepAged(new Set(['active-old']), { force: true });

  for (const file of [...active, ...fresh, freshLog, freshImplicit]) assert.ok(fs.existsSync(file), `kept: ${file}`);
  for (const file of [...gone, oldLog, oldImplicit]) assert.equal(fs.existsSync(file), false, `removed: ${file}`);
  assert.equal(summary.removed, 6, `db + wal + brain + annotation of one session, one log, one implicit: ${JSON.stringify(summary)}`);
  assert.ok(summary.bytes > 0);
  assert.deepEqual(listDir(path.join(stateDir, 'brain')), ['active-old', 'fresh'], 'brain/<id>/ of the expired session is cleaned up too');
  assert.match(logs.join('\n'), /storage gc: age sweep \(7d\) removed 6 item\(s\) \([^)]*\) from 1 session\(s\), logs and implicit state/);

  // Throttled: a new expired session within the hour is left alone unless forced.
  const [late] = ['late-old'].map(id => seedSessionFiles(stateDir, id, { ageDays: 9 }));
  const activeIds = new Set(['active-old']);
  assert.deepEqual(await gc.sweepAged(activeIds), { removed: 0, bytes: 0 });
  assert.ok(fs.existsSync(late[0]));
  assert.equal((await gc.sweepAged(activeIds, { force: true })).removed, 4);
  assert.equal(fs.existsSync(late[0]), false);
  assert.ok(fs.existsSync(active[0]), 'the active session is still protected on a forced sweep');

  // retentionDays = 0 disables the age sweep entirely (read live, like the volatile config).
  retentionDays = 0;
  seedSessionFiles(stateDir, 'never-old', { ageDays: 30 });
  assert.deepEqual(await gc.sweepAged(activeIds, { force: true }), { removed: 0, bytes: 0 });
  assert.equal(fs.existsSync(path.join(stateDir, 'conversations', 'never-old.db')), true);
});

test('age sweep judges a session by its newest database file and only cleans brain/<id>/ that has no database left', async t => {
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-gc-mtime-'));
  t.after(() => fs.rmSync(stateDir, { recursive: true, force: true }));
  const logs = [];
  const logger = { info: m => logs.push(String(m)), warn: m => logs.push(`warn ${m}`), error: m => logs.push(`error ${m}`) };
  const gc = new AgyStorageGc({ stateDir, getRetentionDays: () => 7, logger });

  // Long-lived session: created 8 days ago (brain/ and .db old), the WAL touched today → kept whole.
  const [oldDb, wal, brainFile, annotation] = seedSessionFiles(stateDir, 'long-lived', { ageDays: 8 });
  aged(wal, 0);
  // Same with a fresh .db and an 8-day-old brain/ → kept whole.
  const [freshDb, freshWal, freshBrain, freshAnnotation] = seedSessionFiles(stateDir, 'fresh-db', { ageDays: 8 });
  aged(freshDb, 0);
  // Orphan brain directory without any database, 9 days old inside and out → removed.
  const orphan = path.join(stateDir, 'brain', 'orphan');
  const [orphanFile] = seedSessionFiles(stateDir, 'orphan', { ageDays: 9 });
  fs.rmSync(path.join(stateDir, 'conversations', 'orphan.db'));
  fs.rmSync(path.join(stateDir, 'conversations', 'orphan.db-wal'));
  fs.rmSync(path.join(stateDir, 'annotations', 'orphan.pbtxt'));
  aged(orphan, 9);
  // Orphan brain directory still written to today → kept.
  const liveOrphan = path.join(stateDir, 'brain', 'live-orphan');
  seedSessionFiles(stateDir, 'live-orphan', { ageDays: 9 });
  fs.rmSync(path.join(stateDir, 'conversations', 'live-orphan.db'));
  fs.rmSync(path.join(stateDir, 'conversations', 'live-orphan.db-wal'));
  fs.rmSync(path.join(stateDir, 'annotations', 'live-orphan.pbtxt'));
  aged(path.join(liveOrphan, 'summary.pb'), 0);
  // Everything 9 days old → removed.
  const [goneDb, goneWal, goneBrain, goneAnnotation] = seedSessionFiles(stateDir, 'gone', { ageDays: 9 });

  const summary = await gc.sweepAged(new Set(), { force: true });

  for (const file of [oldDb, wal, brainFile, annotation, freshDb, freshWal, freshBrain, freshAnnotation]) {
    assert.ok(fs.existsSync(file), `kept: ${file}`);
  }
  for (const file of [orphanFile, goneDb, goneWal, goneBrain, goneAnnotation]) {
    assert.equal(fs.existsSync(file), false, `removed: ${file}`);
  }
  assert.equal(summary.removed, 5, 'orphan brain (1) + db, wal, brain, annotation of the expired session (4)');
  assert.deepEqual(listDir(path.join(stateDir, 'brain')), ['fresh-db', 'live-orphan', 'long-lived']);
  assert.match(logs.join('\n'), /age sweep \(7d\) removed 5 item\(s\)[^\n]*from 2 session\(s\)/);
});

test('conversation_summaries.db is dropped after session cleanup or when bloated, and kept otherwise', async t => {
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-gc-sum-'));
  t.after(() => fs.rmSync(stateDir, { recursive: true, force: true }));
  const logs = [];
  const logger = { info: m => logs.push(String(m)), warn: m => logs.push(`warn ${m}`), error: m => logs.push(`error ${m}`) };
  const gc = new AgyStorageGc({ stateDir, getRetentionDays: () => 7, logger });
  const summaries = path.join(stateDir, 'conversation_summaries.db');
  fs.mkdirSync(path.join(stateDir, 'conversations'), { recursive: true });
  fs.writeFileSync(summaries, 'index');
  fs.writeFileSync(`${summaries}-wal`, 'wal');

  assert.deepEqual(await gc.deleteSummariesIfStale(), { removed: 0, bytes: 0 }, 'nothing was deleted, index is small: keep it');
  assert.ok(fs.existsSync(summaries));

  // Deleting a closed session marks the index stale.
  const [db] = seedSessionFiles(stateDir, 'one-shot');
  assert.equal((await gc.deleteSessionFiles(['one-shot'])).removed, 4, 'db + wal + brain + annotation');
  assert.equal(listDir(path.join(stateDir, 'brain')).length, 0, 'brain/<id>/ is removed recursively');
  assert.equal(fs.existsSync(db), false);
  assert.equal((await gc.deleteSummariesIfStale()).removed, 2, 'db + wal');
  assert.equal(fs.existsSync(summaries), false);
  assert.match(logs.at(-1), /stale after session cleanup/);

  // A bloated index is dropped even without any session cleanup.
  fs.writeFileSync(summaries, Buffer.alloc(SUMMARIES_DB_MAX_BYTES + 1));
  assert.equal((await gc.deleteSummariesIfStale()).removed, 1);
  assert.match(logs.at(-1), /\(2\.0 MB exceeds 2\.0 MB\)/);
});

test('red line: a non-isolated state directory refuses every deletion and warns exactly once', async () => {
  const userStateDir = resolveDefaultAgyStateDir();
  const logs = [];
  const logger = { info: m => logs.push(`info ${m}`), warn: m => logs.push(`warn ${m}`), error: m => logs.push(`error ${m}`) };
  const gc = new AgyStorageGc({ stateDir: userStateDir, getRetentionDays: () => 7, logger });
  assert.equal(gc.enabled, false);
  assert.deepEqual(await gc.deleteSessionFiles(['any-session']), { removed: 0, bytes: 0 });
  assert.deepEqual(await gc.sweepAged(new Set(), { force: true }), { removed: 0, bytes: 0 });
  assert.deepEqual(await gc.deleteSummariesIfStale(), { removed: 0, bytes: 0 });
  const warnings = logs.filter(line => line.startsWith('warn '));
  assert.equal(warnings.length, 1, 'one warning, not one per call');
  assert.match(warnings[0], new RegExp(`refusing to delete anything under ${userStateDir}`));
});

// ------------------------------------------------------------------ storage gc through the adapter

test('a catalog probe is a one-shot session: its files are deleted and the summaries index goes with the idle host', { timeout: 10000 }, async t => {
  const f = fixture(t, { transportIdleGraceMs: 80 });
  assert.deepEqual((await f.adapter.listModels('agy-acp')).map(m => m.id), ['gemini-4-carbon']);
  assert.ok(fs.existsSync(path.join(f.stateDir, 'conversation_summaries.db')), 'the host built its summaries index');
  assert.deepEqual(f.sessionsOnDisk(), [], 'the probe session left no trajectory behind');
  assert.deepEqual(f.brainOnDisk(), []);
  assert.ok(f.logs.some(([, msg]) => /storage gc: removed files of 1 closed session\(s\)/.test(msg)), 'the cleanup is summarised in the log');
  await sleep(300);
  assert.ok(f.logs.some(([, msg]) => /closing the idle agy host after 80ms/.test(msg)), 'the host exited');
  assert.equal(fs.existsSync(path.join(f.stateDir, 'conversation_summaries.db')), false, 'the index is dropped once no session and no host are left');
});

test('host idle exit awaits the age sweep before the summaries check, so a swept session also drops conversation_summaries.db', { timeout: 15000 }, async t => {
  const f = fixture(t, { transportIdleGraceMs: 80, idleTtlMs: 100, catalogCache: true });
  // The sweep is throttled to once an hour; a steerable clock moves past the entry sweep.
  const realNow = Date.now.bind(Date);
  let clockOffsetMs = 0;
  t.mock.method(Date, 'now', () => realNow() + clockOffsetMs);
  const summaries = path.join(f.stateDir, 'conversation_summaries.db');

  const t1 = await f.collect('conv', [user('ECHO_PROMPT warm turn')]);
  const warmSessionId = acpSessionOf(t1);
  assert.ok(fs.existsSync(summaries), 'the host built its index; nothing has been deleted yet');
  // A session left behind by an earlier process expires while this conversation idles out.
  const [expiredDb] = seedSessionFiles(f.stateDir, 'leftover', { ageDays: 8 });
  clockOffsetMs = 2 * 60 * 60_000;

  // Slot idle (100ms) → host exit (80ms) → age sweep → summaries check sees the sweep's count. The
  // summaries removal logs only after its companion files are gone, so wait for the log line rather
  // than for the main file, which disappears a few syscalls earlier.
  const logIndex = (pattern) => f.logs.findIndex(([, msg]) => pattern.test(msg));
  await waitFor(() => logIndex(/removed conversation_summaries\.db/) >= 0);
  assert.equal(fs.existsSync(summaries), false);
  assert.equal(fs.existsSync(expiredDb), false);
  assert.ok(fs.existsSync(path.join(f.stateDir, 'conversations', `${warmSessionId}.db`)), 'the warm session is untouched');
  assert.ok(
    logIndex(/age sweep \(7d\) removed 4 item\(s\)/) < logIndex(/removed conversation_summaries\.db \(stale after session cleanup\)/),
    `sweep before summaries removal; log order was:\n${f.logs.map(([level, msg]) => `${level} ${msg}`).join('\n')}`,
  );
});

test('host idle exit never deletes the summaries index under a session or host that is already up', { timeout: 20000 }, async t => {
  const summariesPath = stateDir => path.join(stateDir, 'conversation_summaries.db');
  const hostPids = f => f.logs.filter(([, msg]) => /agy host started pid=\d+/.test(msg)).map(([, msg]) => Number(/pid=(\d+)/.exec(msg)[1]));
  const exitCount = f => f.logs.filter(([, msg]) => /closing the idle agy host after 80ms/.test(msg)).length;
  const release = (f, pid) => fs.writeFileSync(path.join(f.dir, `release-exit-${pid}`), '1');

  // 1. A conversation starts while the previous host is still shutting down.
  const f = fixture(t, { transportIdleGraceMs: 80, catalogCache: true });
  fs.writeFileSync(path.join(f.dir, 'slow-exit'), '1');
  await f.collect('aux-1', [user('ECHO_PROMPT first')], { purpose: 'ephemeral' });
  assert.ok(fs.existsSync(summariesPath(f.stateDir)));
  await waitFor(() => exitCount(f) === 1); // the first host is parked on SIGTERM
  const [host1] = hostPids(f);
  const t2 = await f.collect('conv', [user('ECHO_PROMPT during shutdown')]);
  assert.equal(finishOf(t2).reason.kind, 'stop');
  release(f, host1);
  await waitFor(() => !isAlive(host1));
  await nextMacrotask();
  assert.ok(fs.existsSync(summariesPath(f.stateDir)), 'the live conversation keeps its summaries index');

  // 2. Only a host is up (its one-shot request already finished): still kept, dropped once it is gone too.
  const g = fixture(t, { transportIdleGraceMs: 80, catalogCache: true });
  fs.writeFileSync(path.join(g.dir, 'slow-exit'), '1');
  await g.collect('aux-1', [user('ECHO_PROMPT first')], { purpose: 'ephemeral' });
  await waitFor(() => exitCount(g) === 1);
  const [gHost1] = hostPids(g);
  await g.collect('aux-2', [user('ECHO_PROMPT second')], { purpose: 'ephemeral' });
  const [, gHost2] = hostPids(g);
  assert.notEqual(gHost2, gHost1);
  release(g, gHost1); // inside the new host's idle grace: it has no session yet, but it is alive
  await waitFor(() => !isAlive(gHost1));
  await nextMacrotask();
  assert.ok(fs.existsSync(summariesPath(g.stateDir)), 'the live host keeps its summaries index');
  await waitFor(() => exitCount(g) === 2); // the new host's own idle exit, parked as well
  release(g, gHost2);
  await waitFor(() => !fs.existsSync(summariesPath(g.stateDir)));
});

test('a conversation session superseded by a cold rebuild is closed and its files deleted at once', { timeout: 10000 }, async t => {
  const f = fixture(t);
  const u1 = user('ECHO_PROMPT Turn 1');
  const t1 = await f.collect('conv', [u1]);
  const first = acpSessionOf(t1);
  const a1 = assistantFrom(t1);
  assert.deepEqual(f.sessionsOnDisk(), [first]);

  // A rewritten prefix (compaction, rewind) on the warm slot rebuilds cold on a fresh session.
  const t2 = await f.collect('conv', [user('ECHO_PROMPT Turn 1 (edited)'), a1, user('ECHO_PROMPT Turn 2')]);
  const second = acpSessionOf(t2);
  assert.notEqual(second, first);
  assert.equal(finishOf(t2).reason.kind, 'stop');
  assert.deepEqual(f.sessionsOnDisk(), [second], 'the superseded session is gone, only the fresh one remains');
  assert.deepEqual(f.brainOnDisk(), [second]);
  assert.ok(f.logs.some(([, msg]) => msg.includes('storage gc: removed files of 1 closed session(s)')));
});

test('single-turn auxiliary requests are sent verbatim on a one-shot session whose files are deleted afterwards', { timeout: 10000 }, async t => {
  const f = fixture(t);
  const t1 = await f.collect('main', [user('ECHO_PROMPT main turn')]);
  const main = acpSessionOf(t1);
  const prompt = 'ECHO_PROMPT title: summarize this';
  const aux = await f.collect('main', [user(prompt)], { purpose: 'session-title' });
  const auxSession = acpSessionOf(aux);
  assert.equal(finishOf(aux).reason.kind, 'stop');
  assert.notEqual(auxSession, main);
  assert.equal(occurrences(textOf(aux), 'DbText="'), 0, 'a single-turn request is sent directly: nothing is hydrated into SQLite');
  assert.match(textOf(aux), /Prompt="[^"]*ECHO_PROMPT title: summarize this"/);
  assert.deepEqual(f.sessionsOnDisk(), [main], 'the one-shot session is deleted; the main-line session stays');
});

// ------------------------------------------------------------------ trajectory db guard

test('hydrateAgyConversationDb only writes a freshly created empty database and refuses an existing trajectory', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-hydrate-'));
  try {
    const dbPath = path.join(dir, 'fresh.db');
    const db = new DatabaseSync(dbPath);
    db.exec(`
      CREATE TABLE trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text, trajectory_type integer, source integer);
      CREATE TABLE steps (
        idx integer PRIMARY KEY, step_type integer NOT NULL DEFAULT 0, status integer NOT NULL DEFAULT 0,
        has_subtrajectory numeric NOT NULL DEFAULT false, metadata blob, error_details blob, permissions blob,
        task_details blob, render_info blob, step_payload blob, step_format integer NOT NULL DEFAULT 0
      );
      INSERT INTO trajectory_meta VALUES ('t1', 'fresh', 4, 17);
    `);
    db.close();
    const history = [user('hello'), { id: 'a', role: 'assistant', content: [{ type: 'text', text: 'hi' }] }, user('continue')];
    const steps = convertDshMessagesToAgySteps({ historyMessages: history.slice(0, 2) });
    assert.ok(steps.length > 0);

    const first = hydrateAgyConversationDb({ dbPath, sessionId: 'fresh', steps });
    assert.equal(first.insertedRows, steps.length);
    assert.throws(
      () => hydrateAgyConversationDb({ dbPath, sessionId: 'fresh', steps }),
      /refusing to hydrate agy session fresh: database already holds \d+ steps/,
      'a second hydration of the same database is refused',
    );
    const ro = new DatabaseSync(dbPath, { readOnly: true });
    try {
      assert.equal(ro.prepare('SELECT COUNT(*) AS c FROM steps').get().c, steps.length, 'the existing rows were not touched');
    } finally {
      ro.close();
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// ------------------------------------------------------------------ first-turn byte budget

test('fitPromptPartsToStepBudget keeps the latest input intact, cuts earlier context first and always says so', () => {
  const notice = /dsh-agy-native: input exceeded agy's 176000-byte step limit by \d+ bytes; context was cut to fit, the latest input is kept\]\n/;
  const latest = 'LATEST QUESTION: what is the answer to everything?';
  const parts = [
    { type: 'text', text: `guidelines ${'x'.repeat(10_000)}` },
    { type: 'text', text: `earlier context ${'y'.repeat(200_000)}` },
    { type: 'text', text: latest },
  ];
  const fitted = fitPromptPartsToStepBudget(parts);
  const totalBytes = fitted.reduce((sum, part) => sum + Buffer.byteLength(part.text, 'utf8'), 0);
  assert.ok(totalBytes <= MAX_USER_INPUT_STEP_BYTES, `total ${totalBytes}`);
  assert.equal(fitted[0].type, 'text');
  assert.match(fitted[0].text, notice);
  assert.equal(fitted.at(-1).text, latest, 'the latest input is never truncated when earlier context can go');
  assert.ok(fitted.some(part => part.text.startsWith('guidelines ')), 'small earlier segments that still fit are kept');
  const cut = fitted.find(part => part.text.includes('y'.repeat(100)));
  assert.ok(cut, 'the oversized earlier segment is kept in part');
  assert.match(cut.text, /\[truncated \d+ bytes for step budget\]/, 'and its cut is announced in place');
  assert.ok(Buffer.byteLength(cut.text, 'utf8') < 200_000);

  // Within budget: returned as-is.
  const small = [{ type: 'text', text: 'short' }, { type: 'text', text: latest }];
  assert.deepEqual(fitPromptPartsToStepBudget(small), small);

  // The latest input alone exceeding the budget keeps its tail (middle truncated) with a notice.
  const huge = fitPromptPartsToStepBudget([{ type: 'text', text: `${'z'.repeat(200_000)} ${latest}` }]);
  assert.ok(huge.reduce((sum, part) => sum + Buffer.byteLength(part.text, 'utf8'), 0) <= MAX_USER_INPUT_STEP_BYTES);
  assert.match(huge[0].text, notice);
  assert.ok(huge.at(-1).text.endsWith(latest), 'the tail of the latest input survives');
  assert.match(huge.at(-1).text, /\[truncated \d+ bytes for step budget\]/);

  // Through the real builder: a huge system prompt plus a huge first message and the latest question.
  return buildInitialTurnPromptParts({
    messages: [{ ...user(`${'q'.repeat(190_000)}\n${latest}`), content: [{ type: 'text', text: `${'q'.repeat(190_000)}\n${latest}` }] }],
    systemPrompt: `system ${'s'.repeat(30_000)}`,
  }).then(built => {
    const bytes = built.reduce((sum, part) => sum + Buffer.byteLength(part.text ?? '', 'utf8'), 0);
    assert.ok(bytes <= MAX_USER_INPUT_STEP_BYTES, `built prompt ${bytes} bytes`);
    assert.ok(built.some(part => notice.test(part.text)), 'the truncation is announced to the model');
    assert.ok(built.at(-1).text.endsWith(latest), 'the latest question keeps its tail');
  });
});

// ------------------------------------------------------------------ output truncation

test('truncateToolOutputUtf8 never exceeds maxBytes for tiny budgets, on ASCII, CJK and emoji, and keeps truncation visible', () => {
  const samples = {
    ascii: 'a'.repeat(4_096),
    cjk: '中文字符'.repeat(2_000),
    emoji: '🙂👨‍👩‍👧‍👦'.repeat(1_000),
  };
  const footer = /\n\n\[Output truncated at (\d+) bytes by dsh-agy-native; refine your query or read with offset\/limit\.\]$/;
  for (const maxBytes of [16, 64, 128, 256, 1024]) {
    for (const [name, text] of Object.entries(samples)) {
      const out = truncateToolOutputUtf8(text, maxBytes);
      const bytes = Buffer.byteLength(out, 'utf8');
      assert.ok(bytes <= maxBytes, `${name}@${maxBytes}: ${bytes} bytes`);
      assert.equal(Buffer.from(out, 'utf8').toString('utf8'), out, `${name}@${maxBytes}: no broken code point`);
      if (maxBytes >= 256) {
        // The full footer (≈102 bytes) is used once 32 bytes of content fit beside it.
        assert.match(out, footer, `${name}@${maxBytes}: full footer present`);
      } else {
        assert.ok(out.endsWith('\n[truncated]'), `${name}@${maxBytes}: short marker present`);
      }
    }
  }
  assert.equal(truncateToolOutputUtf8('short', 16), 'short', 'within budget: unchanged');
  assert.equal(truncateToolOutputUtf8('anything', 0), 'anything', 'maxBytes 0 disables truncation');
  assert.equal(truncateToolOutputUtf8('x'.repeat(100), 8), 'x'.repeat(8), 'below the marker size: bare cut at the budget');
});

// ------------------------------------------------------------------ session/resume

test('recovery prefers session/resume (no replay, set_model resent); failure cold-rebuilds; a host without resume uses session/load', { timeout: 20000 }, async t => {
  const f = fixture(t);
  const u1 = user('ECHO_PROMPT Turn 1');
  const t1 = await f.collect('conv', [u1]);
  const sessionId = acpSessionOf(t1);
  const a1 = assistantFrom(t1);
  const resumedHistory = [u1, a1, user('ECHO_PROMPT Turn 2 after restart')];

  // "Restart": close every session and the host, then continue from a fresh adapter on the same data root.
  await f.adapter.dispose();
  let adapter = f.makeAdapter();
  const t2 = await collectChunks(adapter.stream({ provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'conv', messages: resumedHistory }));
  assert.equal(finishOf(t2).reason.kind, 'stop');
  assert.equal(acpSessionOf(t2), sessionId, 'the closed session is reattached');
  let rpc = f.rpc();
  assert.equal(occurrences(rpc, 'session/resume:'), 1);
  assert.equal(occurrences(rpc, 'session/load:'), 0, 'a resume-capable host never replays through session/load');
  assert.equal(occurrences(rpc, 'session/set_model:'), 2, 'set_model is replayed after the resume');
  assert.doesNotMatch(textOf(t2), /historical load event/);
  assert.match(textOf(t2), new RegExp(`Session=${sessionId} Turn=2`));
  assert.deepEqual(f.sessionsOnDisk(), [sessionId], 'resume does not create a new trajectory');

  // agy refusing to resume: warn, then a clean cold rebuild on a fresh session.
  fs.writeFileSync(path.join(f.dir, 'fail-resume'), '1');
  await adapter.dispose();
  adapter = f.makeAdapter();
  const t3 = await collectChunks(adapter.stream({ provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'conv', messages: [...resumedHistory, assistantFrom(t2), user('ECHO_PROMPT Turn 3')] }));
  assert.equal(finishOf(t3).reason.kind, 'stop');
  assert.notEqual(acpSessionOf(t3), sessionId);
  const warn = f.logs.find(([level, msg]) => level === 'warn' && /could not be resumed \(.*No saved session.*\); falling back to cold rebuild/.test(msg));
  assert.ok(warn, 'the failed resume is reported');
  rpc = f.rpc();
  assert.match(rpc.slice(rpc.lastIndexOf('session/resume:')), /^session\/resume:[\s\S]*session\/new:[\s\S]*session\/load:/, 'resume attempt → fresh session → hydrate + load');
  assert.deepEqual(f.sessionsOnDisk().sort(), [sessionId, acpSessionOf(t3)].sort(), 'the refused original is kept untouched; the rebuilt one is added');

  // A host without session/resume falls back to session/load (which replays history).
  fs.writeFileSync(path.join(f.dir, 'no-resume'), '1');
  await adapter.dispose();
  adapter = f.makeAdapter();
  const t4 = await collectChunks(adapter.stream({ provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'conv', messages: [u1, a1, user('ECHO_PROMPT Turn 2 on a load-only host')] }));
  assert.equal(finishOf(t4).reason.kind, 'stop');
  assert.equal(acpSessionOf(t4), sessionId);
  assert.equal(occurrences(f.rpc().slice(rpc.length), 'session/resume:'), 0);
  assert.equal(occurrences(f.rpc().slice(rpc.length), 'session/load:'), 1);
});
