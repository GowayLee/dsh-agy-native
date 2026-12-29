// Regressions for the post-refactor review: rewind detection across idle reclaim and restarts
// (persisted digest index), the start-up sweep sparing sessions a request is about to resume,
// reaping a host that sent a malformed frame but kept running, idle reclaim never handing a
// disposing slot to a new request, one-shot files removed after a gap abort, and an error frame
// that lands after its host exited still reaching the prompt it answers. Offline only: fake `agy`, temporary directories.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { AGY_STATE_DIRNAME, AgyAcpAdapter, Config, planSessionSync, resolveAgyAcpConfig, computeHistoryPrefixDigest } from '../dist/core.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FAKE_AGY_PATH = path.join(__dirname, 'fixtures', 'fake-agy.mjs');
fs.chmodSync(FAKE_AGY_PATH, 0o755);

// Safety net: nothing in this file may reach the real `agy` or ~/.gemini.
const ORIG_AGY_BIN = process.env.AGY_BIN;
process.env.AGY_BIN = FAKE_AGY_PATH;
test.after(() => {
  if (ORIG_AGY_BIN === undefined) delete process.env.AGY_BIN;
  else process.env.AGY_BIN = ORIG_AGY_BIN;
});

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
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
const user = (text, id) => ({ id, role: 'user', content: [{ type: 'text', text }], source: { kind: 'user' } });
const finishOf = chunks => chunks.find(c => c.type === 'finish');
const acpSessionOf = chunks => finishOf(chunks).replayState.response.acpSessionId;
const toolCallsOf = chunks => chunks.filter(c => c.type === 'block-end' && c.block.type === 'tool-call').map(c => c.block);
const occurrences = (text, token) => text.split(token).length - 1;
const toolSchema = name => ({ name, description: name, parameters: { type: 'object', properties: { q: { type: 'string' } } } });
function assistantFrom(chunks, id) {
  return {
    id,
    role: 'assistant',
    content: chunks.filter(c => c.type === 'block-end').map(c => c.block),
    source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: finishOf(chunks).replayState },
  };
}
async function collectChunks(iterable) {
  const chunks = [];
  for await (const chunk of iterable) chunks.push(chunk);
  return chunks;
}

/** Isolated `--gemini-dir`, a digest index file and a fake-agy working directory; adapters share them like restarts do. */
function fixture(t, { idleTtlMs, workingDirectory = true } = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-followup-'));
  fs.writeFileSync(path.join(dir, 'catalog.json'), JSON.stringify([{ modelId: 'gemini-4-carbon', name: 'Carbon' }]));
  const geminiDir = path.join(dir, 'gemini');
  const stateDir = path.join(geminiDir, AGY_STATE_DIRNAME);
  const digestIndexPath = path.join(dir, 'state', 'session-digests.json');
  const logs = [];
  const logger = {
    info: m => logs.push(['info', String(m)]),
    warn: m => logs.push(['warn', String(m)]),
    error: m => logs.push(['error', String(m)]),
  };
  const adapters = [];
  const makeAdapter = (overrides = {}, adapterOptions = {}) => {
    const base = resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, batchWindowMs: 10, ...(workingDirectory ? { workingDirectory: dir } : {}) });
    // `overrides` may carry getters (a steerable idle TTL), so it is read on every request.
    const getConfig = () => ({ ...base, ...(idleTtlMs === undefined ? {} : { idleTtlMs }), ...Object.fromEntries(Object.keys(Object.getOwnPropertyDescriptors(overrides)).map(k => [k, overrides[k]])) });
    const adapter = new AgyAcpAdapter({ getConfig, cacheDir: path.join(dir, 'catalog-cache'), logger, geminiDir, digestIndexPath, ...adapterOptions });
    adapters.push(adapter);
    return adapter;
  };
  t.after(async () => {
    for (const adapter of adapters) await adapter.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return {
    dir, stateDir, digestIndexPath, logs, makeAdapter,
    run: (adapter, sessionId, messages, extra = {}) =>
      collectChunks(adapter.stream({ provider: 'agy-acp', model: 'gemini-4-carbon', sessionId, messages, ...extra })),
    rpc: () => fs.readFileSync(path.join(dir, 'rpc.log'), 'utf8'),
  };
}

// ------------------------------------------------------------------ P1-1 rewind detection

test('after a restart, a rewound history cold-rebuilds while a straight continuation still resumes', { timeout: 20000 }, async t => {
  const f = fixture(t);
  let adapter = f.makeAdapter();
  const u1 = user('ECHO_PROMPT Turn 1', 'u1');
  const t1 = await f.run(adapter, 'conv', [u1]);
  const a1 = assistantFrom(t1, 'a1');
  const u2 = user('ECHO_PROMPT Turn 2', 'u2');
  const t2 = await f.run(adapter, 'conv', [u1, a1, u2]);
  const a2 = assistantFrom(t2, 'a2');
  const sessionId = acpSessionOf(t2);
  assert.equal(acpSessionOf(t1), sessionId, 'both turns share one ACP session');
  const index = JSON.parse(fs.readFileSync(f.digestIndexPath, 'utf8'));
  assert.equal(index[sessionId], finishOf(t2).replayState.response.historyPrefixDigest, 'the index holds the latest synced step');

  // Restart, then continue straight on from turn 2: the anchor is the latest synced step.
  await adapter.dispose();
  adapter = f.makeAdapter();
  const before = f.rpc().length;
  const t3 = await f.run(adapter, 'conv', [u1, a1, u2, a2, user('ECHO_PROMPT Turn 3', 'u3')]);
  assert.equal(acpSessionOf(t3), sessionId, 'a straight continuation resumes the same session');
  assert.equal(occurrences(f.rpc().slice(before), 'session/resume:'), 1);
  assert.equal(occurrences(f.rpc().slice(before), 'session/new:'), 0);

  // Restart, then rewind to turn 1: the trajectory holds turns 2–3 the history no longer has.
  await adapter.dispose();
  adapter = f.makeAdapter();
  const beforeRewind = f.rpc().length;
  const t4 = await f.run(adapter, 'conv', [u1, a1, user('ECHO_PROMPT Turn 2 rewritten', 'u2b')]);
  assert.equal(finishOf(t4).reason.kind, 'stop');
  assert.notEqual(acpSessionOf(t4), sessionId, 'a rewound history never resumes the session that is ahead of it');
  const rewindRpc = f.rpc().slice(beforeRewind);
  assert.equal(occurrences(rewindRpc, 'session/resume:'), 0);
  assert.match(rewindRpc, /session\/new:[\s\S]*session\/load:/, 'cold rebuild: fresh session + hydrate');
});

test('the rewind check ignores an anchor whose session the index never saw', () => {
  const u1 = user('first', 'u1');
  const replay = {
    version: 1, dshSessionId: 'conv', acpSessionId: 'acp-1', rawModelId: 'gemini-4-carbon',
    syncedMessageCount: 1, toolsFingerprint: 'none', historyPrefixDigest: computeHistoryPrefixDigest([u1]),
  };
  const a1 = { id: 'a1', role: 'assistant', content: [{ type: 'text', text: 'ok' }], source: { provider: 'agy-acp', model: 'm', replayState: { response: replay } } };
  const plan = digest => planSessionSync({
    messages: [u1, a1, user('next', 'u2')],
    toolsFingerprint: 'none',
    pendingToolCallIds: new Set(),
    allowResumeFromReplay: true,
    dshSessionId: 'conv',
    syncedPrefixDigestOf: () => digest,
  });
  assert.equal(plan(undefined).kind, 'resume-incremental', 'unknown session: trust the anchor as before');
  assert.equal(plan(replay.historyPrefixDigest).kind, 'resume-incremental', 'anchor is the latest synced step');
  assert.deepEqual(plan('a-later-digest'), { kind: 'cold-full-replay', reason: 'history-rewound-behind-acp-trajectory' });
});

test('deleting a session\'s files also drops it from the digest index', { timeout: 15000 }, async t => {
  const f = fixture(t);
  const adapter = f.makeAdapter();
  const t1 = await f.run(adapter, 'conv', [user('ECHO_PROMPT Turn 1', 'u1')]);
  const sessionId = acpSessionOf(t1);
  assert.ok(JSON.parse(fs.readFileSync(f.digestIndexPath, 'utf8'))[sessionId]);
  // A rewritten prefix on the warm slot supersedes the session: its files go, so does its index entry.
  const t2 = await f.run(adapter, 'conv', [user('ECHO_PROMPT Turn 1 (edited)', 'u1'), assistantFrom(t1, 'a1'), user('ECHO_PROMPT Turn 2', 'u2')]);
  assert.notEqual(acpSessionOf(t2), sessionId);
  await waitFor(() => !fs.existsSync(path.join(f.stateDir, 'conversations', `${sessionId}.db`)));
  await waitFor(() => !(sessionId in JSON.parse(fs.readFileSync(f.digestIndexPath, 'utf8'))));
});

// ------------------------------------------------------------------ P1-2 start-up sweep

test('the first sweep of a process spares the old session the same request is about to resume', { timeout: 15000 }, async t => {
  const f = fixture(t);
  let adapter = f.makeAdapter();
  const u1 = user('ECHO_PROMPT Turn 1', 'u1');
  const t1 = await f.run(adapter, 'conv', [u1]);
  const sessionId = acpSessionOf(t1);
  await adapter.dispose();

  // Eight days later: every file of that session is older than the 7-day retention.
  const stamp = new Date(Date.now() - 8 * 86_400_000);
  const ageTree = target => {
    for (const name of fs.readdirSync(target, { recursive: true })) fs.utimesSync(path.join(target, name), stamp, stamp);
    fs.utimesSync(target, stamp, stamp);
  };
  for (const name of fs.readdirSync(path.join(f.stateDir, 'conversations'))) fs.utimesSync(path.join(f.stateDir, 'conversations', name), stamp, stamp);
  ageTree(path.join(f.stateDir, 'brain', sessionId));

  adapter = f.makeAdapter();
  const t2 = await f.run(adapter, 'conv', [u1, assistantFrom(t1, 'a1'), user('ECHO_PROMPT Turn 2', 'u2')]);
  assert.equal(acpSessionOf(t2), sessionId, 'the old session is resumed, not swept away first');
  assert.ok(fs.existsSync(path.join(f.stateDir, 'conversations', `${sessionId}.db`)), 'its trajectory survives the start-up sweep');
  assert.ok(fs.existsSync(path.join(f.stateDir, 'brain', sessionId)), 'and so does its brain directory');
});

// ------------------------------------------------------------------ P1-3 fatal close reaps the host

test('a host that sends a malformed frame and keeps running is killed and its temp cwd removed', { timeout: 15000 }, async t => {
  const f = fixture(t, { workingDirectory: false });
  const adapter = f.makeAdapter();
  // The fake reads its flag files from its cwd: point it at a known temp cwd by inspecting the first host.
  const t1 = await f.run(adapter, 'conv', [user('ECHO_PROMPT Turn 1', 'u1')]);
  const pid = Number(/fake-sess-(\d+)-/.exec(acpSessionOf(t1))[1]);
  const tempCwd = fs.readlinkSync(`/proc/${pid}/cwd`);
  assert.match(path.basename(tempCwd), /^dsh-agy-native-/, 'the host runs in its own temp cwd');
  fs.writeFileSync(path.join(tempCwd, 'garbage-frame'), '1');

  await assert.rejects(
    f.run(adapter, 'conv', [user('ECHO_PROMPT Turn 1', 'u1'), assistantFrom(t1, 'a1'), user('ECHO_PROMPT Turn 2', 'u2')]),
    /Malformed JSON-RPC frame/,
    'the malformed frame fails the turn',
  );
  assert.ok(f.logs.some(([level, msg]) => level === 'error' && /Malformed JSON-RPC frame/.test(msg)), 'the fatal close is logged');
  await waitFor(() => !isAlive(pid));
  await waitFor(() => !fs.existsSync(tempCwd));
});

// ------------------------------------------------------------------ stable default cwd across hosts

test('without workingDirectory, every host runs in the same default cwd, which outlives the adapter', { timeout: 15000 }, async t => {
  const f = fixture(t, { workingDirectory: false });
  const defaultWorkingDirectory = path.join(f.dir, 'workspace');
  const cwdOf = chunks => fs.readlinkSync(`/proc/${Number(/fake-sess-(\d+)-/.exec(acpSessionOf(chunks))[1])}/cwd`);
  const u1 = user('ECHO_PROMPT Turn 1', 'u1');
  let adapter = f.makeAdapter({}, { defaultWorkingDirectory });
  const t1 = await f.run(adapter, 'conv', [u1]);
  assert.equal(cwdOf(t1), defaultWorkingDirectory, 'the first host runs in the default cwd');
  await adapter.dispose();
  assert.ok(fs.existsSync(defaultWorkingDirectory), 'disposing the host keeps the default cwd');

  adapter = f.makeAdapter({}, { defaultWorkingDirectory });
  const t2 = await f.run(adapter, 'conv', [u1, assistantFrom(t1, 'a1'), user('ECHO_PROMPT Turn 2', 'u2')]);
  assert.equal(acpSessionOf(t2), acpSessionOf(t1), 'the session is resumed');
  // The resumed session keeps its id (and the old pid in it), so look the new host up by its cwd.
  const hostsInDefaultCwd = fs.readdirSync('/proc').filter(pid => /^\d+$/.test(pid)).filter(pid => {
    try { return fs.readlinkSync(`/proc/${pid}/cwd`) === defaultWorkingDirectory; } catch { return false; }
  });
  assert.ok(hostsInDefaultCwd.length > 0, 'the resuming host runs in the same cwd');
});

// ------------------------------------------------------------------ 'exit' before stdout drain

test('an error frame still in the pipe when its host exits rejects the prompt with that frame, not a generic exit', { timeout: 15000 }, async t => {
  const f = fixture(t);
  const adapter = f.makeAdapter();
  const u1 = user('ECHO_PROMPT Turn 1', 'u1');
  const t1 = await f.run(adapter, 'conv', [u1]);
  const pid = Number(/fake-sess-(\d+)-/.exec(acpSessionOf(t1))[1]);
  fs.writeFileSync(path.join(f.dir, 'crash-after-frame'), '1');
  const turn = f.run(adapter, 'conv', [u1, assistantFrom(t1, 'a1'), user('ECHO_PROMPT Turn 2', 'u2')]);
  // A dead pid lingers as a zombie until the client reaps it, and that reap is what emits 'exit':
  // once the pid is gone the adapter has handled the exit, so the frame now lands strictly after it.
  await waitFor(() => !isAlive(pid));
  fs.writeFileSync(path.join(f.dir, 'release-crash-frame'), '1');
  await assert.rejects(turn, /CRASH_AFTER_FRAME_MARKER/);
});

// ------------------------------------------------------------------ P2 idle reclaim vs. new request

test('a request arriving while an idle slot closes its session gets a fresh slot, so the host is not shut under it', { timeout: 15000 }, async t => {
  // Short idle TTL for the first reclaim, then a long one so the second turn's slot stays warm.
  let idleTtlMs = 50;
  const f = fixture(t);
  const adapter = f.makeAdapter({ get idleTtlMs() { return idleTtlMs; } }, { transportIdleGraceMs: 30 });
  const u1 = user('ECHO_PROMPT Turn 1', 'u1');
  const t1 = await f.run(adapter, 'conv', [u1]);
  const sessionId = acpSessionOf(t1);
  // Hold session/close open so the reclaim is still in flight when the next turn starts.
  fs.writeFileSync(path.join(f.dir, 'slow-close'), '1');
  await waitFor(() => f.rpc().includes('session/close:'));
  idleTtlMs = 60_000;

  const t2 = await f.run(adapter, 'conv', [u1, assistantFrom(t1, 'a1'), user('ECHO_PROMPT Turn 2', 'u2')]);
  assert.equal(acpSessionOf(t2), sessionId, 'the new slot resumes the reclaimed session');
  fs.unlinkSync(path.join(f.dir, 'slow-close'));
  const pid = Number(/fake-sess-(\d+)-/.exec(sessionId)[1]);
  // The first reclaim finishes now; it must neither unbind the new slot nor drop it from the pool.
  // The fake logs the acknowledgement once the delayed close is answered; give the reclaim's
  // continuation (unbind, idle bookkeeping, a transport idle grace of 30ms) time to act on it.
  await waitFor(() => f.rpc().includes('ack/session-close'));
  await sleep(150);
  assert.ok(!f.logs.some(([, msg]) => /no ACP session left; closing the idle agy host/.test(msg)), 'the host serving the live turn is not closed as idle');
  assert.ok(isAlive(pid), 'the host is still running for the warm conversation');
});

// ------------------------------------------------------------------ P2 one-shot files after a gap abort

test('a one-shot turn aborted between tool steps leaves no trajectory behind', { timeout: 15000 }, async t => {
  const f = fixture(t);
  const adapter = f.makeAdapter();
  // Warm the catalog first so only the auxiliary turn creates a session.
  await adapter.listModels('agy-acp');
  await waitFor(() => (fs.existsSync(path.join(f.stateDir, 'conversations')) ? fs.readdirSync(path.join(f.stateDir, 'conversations')).filter(n => n.endsWith('.db')).length === 0 : true));
  const ac = new AbortController();
  // No sessionId: an unkeyed request runs on a one-shot slot, like every auxiliary call.
  const step1 = await collectChunks(adapter.stream({
    provider: 'agy-acp', model: 'gemini-4-carbon',
    messages: [user('CALL_PARALLEL_TOOLS', 'u1')], tools: [toolSchema('get_left'), toolSchema('get_right')], signal: ac.signal,
  }));
  const sessionId = acpSessionOf(step1);
  assert.equal(finishOf(step1).reason.kind, 'tool-calls');
  assert.ok(fs.existsSync(path.join(f.stateDir, 'conversations', `${sessionId}.db`)));
  ac.abort(new Error('user pressed stop'));
  await waitFor(() => !fs.existsSync(path.join(f.stateDir, 'conversations', `${sessionId}.db`)));
  await waitFor(() => !fs.existsSync(path.join(f.stateDir, 'brain', sessionId)));
});

// ------------------------------------------------------------------ P2 config surface

test('models[].contextWindow rejects 0 instead of silently dropping it', () => {
  assert.throws(() => Config({ models: [{ id: 'gemini-4-neon', contextWindow: 0 }] }), /expected number >= 1/);
  assert.doesNotThrow(() => Config({ models: [{ id: 'gemini-4-neon', contextWindow: 1 }] }));
});
