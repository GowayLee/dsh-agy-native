// Wave 1 stability regressions: everything here runs offline against the fake `agy`
// (test/fixtures/fake-agy.mjs) or in-memory fakes; nothing touches the network or the
// user's real AGY state directory.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { AgyAcpAdapter, AgyModelCatalog, resolveAgyAcpConfig } from '../dist/core.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FAKE_AGY_PATH = path.join(__dirname, 'fixtures', 'fake-agy.mjs');
fs.chmodSync(FAKE_AGY_PATH, 0o755);

const SUITE_AGY_STATE_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-stability-state-'));
const ORIG_AGY_STATE_DIR = process.env.AGY_STATE_DIR;
process.env.AGY_STATE_DIR = SUITE_AGY_STATE_DIR;
test.after(() => {
  if (ORIG_AGY_STATE_DIR === undefined) delete process.env.AGY_STATE_DIR;
  else process.env.AGY_STATE_DIR = ORIG_AGY_STATE_DIR;
  fs.rmSync(SUITE_AGY_STATE_DIR, { recursive: true, force: true });
});

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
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
function fixture(t, { idleTtlMs } = {}) {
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
    catalog: new AgyModelCatalog(dir),
    logger,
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
  await sleep(200);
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
  await sleep(60);
  const second = new AbortController();
  const p2 = f.collect('queued', [user('second turn')], { signal: second.signal });
  await sleep(30);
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
  await sleep(250); // the fake drops its HTTP request at ~80ms and closes the prompt at ~200ms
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
  setTimeout(() => ac.abort(new Error('stop it')), 60);
  await assert.rejects(
    f.collect('cancel', [user('WAIT_UNTIL_CANCELLED')], { signal: ac.signal }),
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
  const a1 = await f.collect('A', [user('hello')]);
  const host1 = hostPidOf(a1);
  f.markHostStale(host1);

  // A's next turn keeps its warm ACP session on the retiring host.
  const a2 = await f.collect('A', [user('hello'), assistantFrom(a1), user('again')]);
  assert.equal(acpSessionOf(a2), acpSessionOf(a1), 'an active session is not interrupted by the retirement');
  assert.ok(f.logs.some(([, msg]) => new RegExp(`retiring agy host pid=${host1}`).test(msg)), 'the retirement is logged');

  // A brand-new session needs a host that can still spawn workers.
  const b1 = await f.collect('B', [user('hello')]);
  const host2 = hostPidOf(b1);
  assert.notEqual(host2, host1);
  assert.ok(f.logs.some(([, msg]) => new RegExp(`agy host started pid=${host2}`).test(msg)));

  // The retired host exits once its last session is gone, and only then.
  assert.ok(!f.logs.some(([, msg]) => /closing retired agy host/.test(msg)));
  await sleep(400); // A's idle TTL (150ms) elapses
  assert.ok(f.logs.some(([, msg]) => msg === `closing retired agy host pid=${host1}: last session released`));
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
  const beforeFork = f.rpc();
  const c1 = await f.collect('C', [user('hello')]);
  const forkDelta = f.rpc().slice(beforeFork.length);
  assert.equal(occurrences(forkDelta, 'session/new'), 2);
  assert.equal(occurrences(forkDelta, 'session/prompt'), 1, 'the prompt itself is never retried');
  assert.equal(finishOf(c1).reason.kind, 'stop');
  const host2 = hostPidOf(c1);
  assert.notEqual(host2, host1);
  assert.ok(f.logs.some(([, msg]) => new RegExp(`retiring agy host pid=${host1}.*fork/exec`).test(msg)));
  assert.ok(f.logs.some(([, msg]) => new RegExp(`retried session/new once on fresh agy host pid=${host2}`).test(msg)));

  // A keeps running on the retired host, untouched.
  const a2 = await f.collect('A', [user('hello'), assistantFrom(a1), user('again')]);
  assert.equal(acpSessionOf(a2), acpSessionOf(a1));
  assert.equal(hostPidOf(a2), host1);
});
