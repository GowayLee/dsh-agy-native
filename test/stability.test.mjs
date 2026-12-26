// Wave 1 stability regressions: everything here runs offline against the fake `agy`
// (test/fixtures/fake-agy.mjs) or in-memory fakes; nothing touches the network or the
// user's real AGY state directory.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { AgyAcpAdapter, resolveAgyAcpConfig } from '../dist/core.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FAKE_AGY_PATH = path.join(__dirname, 'fixtures', 'fake-agy.mjs');
fs.chmodSync(FAKE_AGY_PATH, 0o755);

const SUITE_AGY_STATE_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-stability-state-'));
const ORIG_AGY_STATE_DIR = process.env.AGY_STATE_DIR;
process.env.AGY_STATE_DIR = SUITE_AGY_STATE_DIR;
// Safety net: an adapter constructed without an explicit path resolves AGY_BIN, so no test in this
// file can ever spawn the real `agy` against the user's ~/.gemini.
const ORIG_AGY_BIN = process.env.AGY_BIN;
process.env.AGY_BIN = FAKE_AGY_PATH;
test.after(() => {
  if (ORIG_AGY_STATE_DIR === undefined) delete process.env.AGY_STATE_DIR;
  else process.env.AGY_STATE_DIR = ORIG_AGY_STATE_DIR;
  if (ORIG_AGY_BIN === undefined) delete process.env.AGY_BIN;
  else process.env.AGY_BIN = ORIG_AGY_BIN;
  fs.rmSync(SUITE_AGY_STATE_DIR, { recursive: true, force: true });
});

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
/** Poll `condition` until it holds; fails loudly instead of sleeping a guessed interval. */
async function waitFor(condition, { timeoutMs = 5000, intervalMs = 5 } = {}) {
  const deadline = Date.now() + timeoutMs;
  while (!(await condition())) {
    if (Date.now() > deadline) throw new Error('waitFor: condition not met in time');
    await sleep(intervalMs);
  }
}
const occurrences = (text, token) => text.split(token).length - 1;

const user = (text, id = 'u') => ({ id, role: 'user', content: [{ type: 'text', text }], source: { kind: 'user' } });
const toolResult = (toolCallId, text, id = 't') => ({
  id, role: 'tool', toolCallId, content: [{ type: 'text', text }], source: { kind: 'tool' },
});
const toolSchema = name => ({ name, description: name, parameters: { type: 'object', properties: { q: { type: 'string' } } } });

const finishOf = chunks => chunks.find(c => c.type === 'finish');
const toolCallsOf = chunks => chunks.filter(c => c.type === 'block-end' && c.block.type === 'tool-call').map(c => c.block);
const textOf = chunks => chunks.filter(c => c.type === 'block-end' && c.block.type === 'text').map(c => c.block.text).join('');
const acpSessionOf = chunks => finishOf(chunks).replayState.response.acpSessionId;
const hostPidOf = chunks => Number(/fake-sess-(\d+)-/.exec(acpSessionOf(chunks))?.[1]);
/** The assistant message a finished step contributes to the next request. */
function assistantFrom(chunks, id = 'a') {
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

/**
 * One working directory (catalog.json + rpc.log), a capturing logger and a host-staleness
 * probe driven by a `stale-host` flag file (stands in for "the binary on disk changed").
 */
function fixture(t, { idleTtlMs, transportIdleGraceMs } = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-stability-'));
  fs.writeFileSync(path.join(dir, 'catalog.json'), JSON.stringify([{ modelId: 'gemini-4-carbon', name: 'Carbon' }]));
  const logs = [];
  const logger = {
    info: m => logs.push(['info', String(m)]),
    warn: m => logs.push(['warn', String(m)]),
    error: m => logs.push(['error', String(m)]),
  };
  const cfg = {
    ...resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, batchWindowMs: 10, workingDirectory: dir }),
    ...(idleTtlMs === undefined ? {} : { idleTtlMs }),
  };
  // "The binary under this host was replaced": the probe targets one host pid, exactly like
  // comparing /proc/<pid>/exe with the file on disk would for a host started before an upgrade.
  let stalePid;
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    cacheDir: dir,
    logger,
    transportIdleGraceMs,
    hostStaleReasonProbe: client => (client.pid === stalePid ? 'host exe replaced on disk (test)' : undefined),
  });
  t.after(async () => {
    await adapter.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  const stream = (sessionId, messages, { tools = [], signal } = {}) =>
    adapter.stream({ provider: 'agy-acp', model: 'gemini-4-carbon', sessionId, messages, tools, signal });
  return {
    dir, logs, adapter, stream,
    collect: (...args) => collectChunks(stream(...args)),
    rpc: () => fs.readFileSync(path.join(dir, 'rpc.log'), 'utf8'),
    markHostStale: pid => { stalePid = pid; },
  };
}

test('a tool batch that lands while DSH is still consuming the previous one joins the same step instead of being lost', { timeout: 10000 }, async t => {
  const f = fixture(t);
  const tools = [toolSchema('get_left'), toolSchema('get_right')];
  const iterator = f.stream('slow-consumer', [user('CALL_STRAGGLER_TOOLS')], { tools })[Symbol.asyncIterator]();
  const chunks = [];
  // Receive the first batch (0ms), then stall past the second batch (55ms) before pulling again.
  for (;;) {
    const { value, done } = await iterator.next();
    if (done) break;
    chunks.push(value);
    if (value.type === 'block-end' && value.block.type === 'tool-call') break;
  }
  // Deliberate consumer stall past the fake's second batch (55ms): this is the condition under test.
  await sleep(150);
  for (;;) {
    const { value, done } = await iterator.next();
    if (done) break;
    chunks.push(value);
  }
  const calls = toolCallsOf(chunks);
  assert.equal(finishOf(chunks).reason.kind, 'tool-calls');
  assert.deepEqual(calls.map(c => c.name).sort(), ['get_left', 'get_right'], 'both stragglers are delivered in one step');
  assert.equal(new Set(calls.map(c => c.id)).size, 2);
  assert.equal(chunks.filter(c => c.type === 'usage').length, 1, 'one usage report for the merged step');
});

test('aborting while DSH executes tool calls cancels the suspended ACP turn and leaves the session clean', { timeout: 10000 }, async t => {
  const f = fixture(t);
  const tools = [toolSchema('get_left'), toolSchema('get_right')];
  const ac = new AbortController();
  const step1 = await f.collect('gap-abort', [user('CALL_PARALLEL_TOOLS')], { tools, signal: ac.signal });
  const calls = toolCallsOf(step1);
  assert.equal(calls.length, 2);
  assert.equal(finishOf(step1).reason.kind, 'tool-calls');
  assert.doesNotMatch(f.rpc(), /session\/cancel/, 'the tool step itself completed; nothing was cancelled yet');

  ac.abort(new Error('user pressed stop'));
  await waitFor(() => occurrences(f.rpc(), 'session/close') === 1);
  assert.equal(occurrences(f.rpc(), 'session/cancel'), 1, 'the suspended prompt is cancelled');
  assert.equal(occurrences(f.rpc(), 'session/close'), 1, 'and the ACP session is closed');
  assert.ok(
    f.logs.some(([level, msg]) => level === 'info' && /abort arrived while DSH was executing tool calls \(user pressed stop\)/.test(msg)),
    'the gap abort is explained in the log',
  );

  // The next turn rebuilds from history and runs to completion with nothing left pending.
  const step2 = await f.collect('gap-abort', [
    user('CALL_PARALLEL_TOOLS'), assistantFrom(step1), ...calls.map((c, i) => toolResult(c.id, `RESULT_${i}`, `t${i}`)),
  ], { tools });
  assert.equal(finishOf(step2).reason.kind, 'stop');
  assert.equal(f.rpc().endsWith('session/prompt:\n'), true);
});

test('an abort while queued behind the session\'s in-flight turn rejects at once and leaves that turn running', { timeout: 10000 }, async t => {
  const f = fixture(t);
  const first = new AbortController();
  const p1 = f.collect('queued', [user('WAIT_UNTIL_CANCELLED')], { signal: first.signal });
  await waitFor(() => fs.existsSync(path.join(f.dir, 'rpc.log')) && f.rpc().includes('session/prompt:'));
  const second = new AbortController();
  const p2 = f.collect('queued', [user('second turn')], { signal: second.signal });
  // p2 is queued once its generator ran up to the lock; one macrotask is enough for that.
  await new Promise(resolve => setImmediate(resolve));
  const startedAt = Date.now();
  second.abort(new Error('user stop'));
  await assert.rejects(p2, err => /user stop/.test(err.message) && (err.code === 'ABORTED' || err.name === 'AbortError'));
  assert.ok(Date.now() - startedAt < 400, 'the queued turn must not wait for the in-flight one');
  assert.doesNotMatch(f.rpc(), /session\/cancel/, 'the in-flight turn was not touched');

  first.abort(new Error('first stop'));
  await assert.rejects(p1, /first stop/);
  assert.equal(occurrences(f.rpc(), 'session/prompt'), 1, 'the queued turn never reached agy');
});

test('a claimed tool call whose MCP connection drops is reported and the session keeps working', { timeout: 10000 }, async t => {
  const f = fixture(t);
  const tools = [toolSchema('get_left')];
  const step1 = await f.collect('drop', [user('CALL_TOOL_DISCONNECT')], { tools });
  const [call] = toolCallsOf(step1);
  assert.ok(call, 'the call was already handed to DSH');
  // The fake drops its HTTP request at ~80ms; the loss is reported once the bridge sees it.
  await waitFor(() => f.logs.some(([, msg]) => /was claimed by DSH but/.test(msg)));
  const lost = f.logs.find(([, msg]) => /was claimed by DSH but/.test(msg));
  assert.ok(lost, 'the lost call is logged, never silently absorbed');
  assert.match(lost[1], new RegExp(call.id));
  assert.match(lost[1], /get_left/);

  // DSH still finished the tool; the conversation continues warm on the same ACP session.
  const step2 = await f.collect('drop', [user('CALL_TOOL_DISCONNECT'), assistantFrom(step1), toolResult(call.id, 'RESULT_ANYWAY')], { tools });
  assert.equal(finishOf(step2).reason.kind, 'stop');
  assert.equal(acpSessionOf(step2), acpSessionOf(step1));
  assert.match(textOf(step2), /Turn=2/);
});

test('terminal stopReasons are reported honestly: refusal → CONTENT_REFUSED, unknown → INVALID_RESPONSE, cancel → ABORTED, never re-prompted', { timeout: 10000 }, async t => {
  const f = fixture(t);
  await assert.rejects(f.collect('refuse', [user('REFUSAL_FINAL')]), err => err.code === 'CONTENT_REFUSED' && /refus/.test(err.message));
  await assert.rejects(
    f.collect('unknown', [user('UNKNOWN_STOP_FINAL')]),
    err => err.code === 'INVALID_RESPONSE' && /weird_future_reason/.test(err.message),
  );
  const ac = new AbortController();
  const cancelled = f.collect('cancel', [user('WAIT_UNTIL_CANCELLED')], { signal: ac.signal });
  await waitFor(() => occurrences(f.rpc(), 'session/prompt') === 3);
  ac.abort(new Error('stop it'));
  await assert.rejects(
    cancelled,
    err => err.code === 'ABORTED' && /stop it/.test(err.message),
  );
  assert.equal(occurrences(f.rpc(), 'session/prompt'), 3, 'one prompt per turn, no continuation nudge');
  assert.equal(occurrences(f.rpc(), 'session/cancel'), 1);
});

test('agy built-in read_file on an audio file is rejected: only DSH-registered tools are ever approved', { timeout: 10000 }, async t => {
  const f = fixture(t);
  const chunks = await f.collect('perm', [user('PERMISSION_READ_FILE')], { tools: [toolSchema('get_left')] });
  assert.equal(finishOf(chunks).reason.kind, 'stop');
  assert.equal(textOf(chunks), 'read_file=reject_once');
});

test('a host whose binary was replaced is retired without interrupting its sessions; new sessions move to a fresh host and the old one exits last', { timeout: 15000 }, async t => {
  const f = fixture(t, { idleTtlMs: 150 });
  const tools = [toolSchema('get_left'), toolSchema('get_right')];
  const a1 = await f.collect('A', [user('hello')], { tools });
  const d1 = await f.collect('D', [user('hello')]);
  const host1 = hostPidOf(a1);
  assert.equal(hostPidOf(d1), host1);
  f.markHostStale(host1);

  // A's next turn keeps its warm ACP session on the retiring host.
  const a2 = await f.collect('A', [user('hello'), assistantFrom(a1), user('again')], { tools });
  assert.equal(acpSessionOf(a2), acpSessionOf(a1), 'an active session is not interrupted by the retirement');
  assert.ok(f.logs.some(([, msg]) => new RegExp(`retiring agy host pid=${host1}`).test(msg)), 'the retirement is logged');

  // A brand-new session needs a host that can still spawn workers. It must carry its DSH
  // tools across the switch: the first turn calls them and DSH's results flow back.
  const b1 = await f.collect('B', [user('CALL_PARALLEL_TOOLS')], { tools });
  const host2 = hostPidOf(b1);
  assert.notEqual(host2, host1);
  assert.ok(f.logs.some(([, msg]) => new RegExp(`agy host started pid=${host2}`).test(msg)));
  assert.equal(finishOf(b1).reason.kind, 'tool-calls', 'tools declared on the fresh host endpoint');
  const b1Calls = toolCallsOf(b1);
  assert.deepEqual(b1Calls.map(c => c.name).sort(), ['get_left', 'get_right']);
  const b2 = await f.collect('B', [
    user('CALL_PARALLEL_TOOLS'), assistantFrom(b1),
    toolResult(b1Calls.find(c => c.name === 'get_left').id, 'LEFT_RESULT'),
    toolResult(b1Calls.find(c => c.name === 'get_right').id, 'RIGHT_RESULT'),
  ], { tools });
  assert.equal(finishOf(b2).reason.kind, 'stop');
  assert.equal(textOf(b2), 'Combined=LEFT_RESULT+RIGHT_RESULT');
  assert.equal(acpSessionOf(b2), acpSessionOf(b1), 'results resolve the very session the fresh host opened');

  // A prefix rewrite (compaction) forces A to open a new ACP session: that moves it off the
  // retiring host, and the endpoint created by the switch must carry the tools too.
  const a3 = await f.collect('A', [
    user('hello (compacted)'), assistantFrom(a1), user('again'), assistantFrom(a2), user('CALL_PARALLEL_TOOLS'),
  ], { tools });
  assert.equal(finishOf(a3).reason.kind, 'tool-calls', 'tools declared on the endpoint created by the host switch');
  assert.deepEqual(toolCallsOf(a3).map(c => c.name).sort(), ['get_left', 'get_right']);
  assert.equal(hostPidOf(a3), host2, 'a brand-new ACP session lands on the fresh host');
  assert.ok(f.logs.some(([, msg]) => new RegExp(`ACP session A moves from agy host pid=${host1} to pid=${host2}`).test(msg)));

  // The retired host exits once its last session (D) is gone, and only then.
  assert.ok(!f.logs.some(([, msg]) => /closing retired agy host/.test(msg)));
  // D's idle TTL (150ms) elapses and releases the retired host.
  await waitFor(() => f.logs.some(([, msg]) => msg === `closing retired agy host pid=${host1}: last session released`));
  assert.ok(!f.logs.some(([, msg]) => new RegExp(`closing retired agy host pid=${host2}`).test(msg)), 'the live host stays up');
});
test('session/new failing with -32603 fork/exec is retried exactly once on a fresh host; other -32603 failures surface as they are', { timeout: 15000 }, async t => {
  const f = fixture(t);
  const a1 = await f.collect('A', [user('hello')]);
  const host1 = hostPidOf(a1);

  // A configuration failure is not a stale host: no retry, no retirement.
  fs.writeFileSync(path.join(f.dir, 'fail-new-lsp'), '1');
  const beforeLsp = f.rpc();
  await assert.rejects(f.collect('B', [user('hello')]), /language server failed to start/);
  const lspDelta = f.rpc().slice(beforeLsp.length);
  assert.equal(occurrences(lspDelta, 'session/new'), 1);
  assert.equal(occurrences(lspDelta, 'session/prompt'), 0);
  assert.ok(!f.logs.some(([, msg]) => /retiring agy host/.test(msg)));

  // fork/exec means the host binary is gone: retire it and retry the side-effect-free call once.
  fs.writeFileSync(path.join(f.dir, 'fail-new-fork-exec'), '1');
  const tools = [toolSchema('get_left'), toolSchema('get_right')];
  const beforeFork = f.rpc();
  const c1 = await f.collect('C', [user('CALL_PARALLEL_TOOLS')], { tools });
  const forkDelta = f.rpc().slice(beforeFork.length);
  assert.equal(occurrences(forkDelta, 'session/new'), 2);
  assert.equal(occurrences(forkDelta, 'session/prompt'), 1, 'the prompt itself is never retried');
  assert.equal(finishOf(c1).reason.kind, 'tool-calls', 'tools declared on the endpoint created by the retry');
  const c1Calls = toolCallsOf(c1);
  assert.deepEqual(c1Calls.map(c => c.name).sort(), ['get_left', 'get_right']);
  const host2 = hostPidOf(c1);
  assert.notEqual(host2, host1);
  assert.ok(f.logs.some(([, msg]) => new RegExp(`retiring agy host pid=${host1}.*fork/exec`).test(msg)));
  assert.ok(f.logs.some(([, msg]) => new RegExp(`retried session/new once on fresh agy host pid=${host2}`).test(msg)));
  const c2 = await f.collect('C', [
    user('CALL_PARALLEL_TOOLS'), assistantFrom(c1),
    ...c1Calls.map((c, i) => toolResult(c.id, `RETRY_RESULT_${i}`)),
  ], { tools });
  assert.equal(finishOf(c2).reason.kind, 'stop');
  assert.match(textOf(c2), /^Combined=RETRY_RESULT_\d\+RETRY_RESULT_\d$/);
  assert.equal(acpSessionOf(c2), acpSessionOf(c1));

  // A keeps running on the retired host, untouched.
  const a2 = await f.collect('A', [user('hello'), assistantFrom(a1), user('again')]);
  assert.equal(acpSessionOf(a2), acpSessionOf(a1));
  assert.equal(hostPidOf(a2), host1);
});

test('a queued request that aborts hands its queue place to the still-running turn, never to the request behind it', { timeout: 10000 }, async t => {
  const f = fixture(t);
  const first = new AbortController();
  const t1 = f.collect('queue', [user('WAIT_UNTIL_CANCELLED')], { signal: first.signal });
  await waitFor(() => fs.existsSync(path.join(f.dir, 'rpc.log')) && f.rpc().includes('session/prompt:'));
  const second = new AbortController();
  const t2 = f.collect('queue', [user('second')], { signal: second.signal });
  await new Promise(resolve => setImmediate(resolve));
  let t3Started = false;
  const t3 = f.collect('queue', [user('third')]).then(chunks => { t3Started = true; return chunks; });
  await new Promise(resolve => setImmediate(resolve));
  second.abort(new Error('skip the second'));
  await assert.rejects(t2, /skip the second/);
  // A negative check: nothing may happen, so there is no event to wait for. 80ms is ample for a
  // wrongly released lock to send t3's prompt to the fake.
  await sleep(80);
  assert.equal(occurrences(f.rpc(), 'session/prompt'), 1, 'the third request must not reach agy while the first turn runs');
  assert.equal(t3Started, false);
  assert.doesNotMatch(f.rpc(), /session\/cancel/, 'the running turn was not disturbed by the aborted neighbour');
  first.abort(new Error('done waiting'));
  await assert.rejects(t1, /done waiting/);
  const t3Chunks = await t3;
  assert.equal(finishOf(t3Chunks).reason.kind, 'stop');
  assert.equal(occurrences(f.rpc(), 'session/prompt'), 2, 'the third request runs right after the first turn ends');
});

test('a turn started while a gap abort is still closing the old session waits for it and keeps its own session', { timeout: 10000 }, async t => {
  const f = fixture(t);
  const tools = [toolSchema('get_left'), toolSchema('get_right')];
  // The old session's `session/close` reply takes 300ms: the teardown is still in flight
  // when the next turn starts 50ms after the abort.
  fs.writeFileSync(path.join(f.dir, 'slow-close'), '1');
  const ac = new AbortController();
  const step1 = await f.collect('gap', [user('CALL_PARALLEL_TOOLS')], { tools, signal: ac.signal });
  const calls = toolCallsOf(step1);
  assert.equal(calls.length, 2);
  ac.abort(new Error('stop'));
  await waitFor(() => f.rpc().includes('session/close:'));
  assert.ok(!f.rpc().includes('ack/session-close'), 'the old session is still being closed in the background');
  const messages = [user('CALL_PARALLEL_TOOLS'), assistantFrom(step1), ...calls.map((c, i) => toolResult(c.id, `RESULT_${i}`))];
  const step2 = await f.collect('gap', messages, { tools });
  assert.equal(finishOf(step2).reason.kind, 'stop');
  assert.equal(occurrences(f.rpc(), 'session/cancel'), 1);
  assert.equal(occurrences(f.rpc(), 'session/close'), 2, 'old session (teardown) + fresh session (hydration reload), nothing else');
  assert.ok(f.logs.some(([, msg]) => /abort arrived while DSH was executing tool calls/.test(msg)));
  // The late teardown must not have touched the new session: the conversation continues warm on it.
  const afterStep2 = f.rpc();
  const step3 = await f.collect('gap', [...messages, assistantFrom(step2, 'a2'), user('and now?')], { tools });
  assert.equal(finishOf(step3).reason.kind, 'stop');
  assert.equal(acpSessionOf(step3), acpSessionOf(step2), 'the new session survived the previous turn\'s teardown');
  assert.equal(f.rpc().slice(afterStep2.length), 'session/prompt:\n', 'warm continuation: one prompt, no rebuild');
});

test('after a catalog-only probe the shared host exits once the transport idle grace elapses', { timeout: 10000 }, async t => {
  const f = fixture(t, { transportIdleGraceMs: 80 });
  const models = await f.adapter.listModels('agy-acp');
  assert.deepEqual(models.map(m => m.id), ['gemini-4-carbon']);
  const started = f.logs.find(([, msg]) => /agy host started pid=\d+/.test(msg));
  const hostPid = Number(/pid=(\d+)/.exec(started[1])[1]);
  await waitFor(() => f.logs.some(([, msg]) => msg === 'no ACP session left; closing the idle agy host after 80ms'));
  await waitFor(() => {
    try {
      process.kill(hostPid, 0);
      return false;
    } catch (error) {
      return error.code === 'ESRCH';
    }
  });
  // The next request lazily starts a fresh host.
  const chunks = await f.collect('later', [user('hello')]);
  assert.equal(finishOf(chunks).reason.kind, 'stop');
  assert.notEqual(hostPidOf(chunks), hostPid);
});
