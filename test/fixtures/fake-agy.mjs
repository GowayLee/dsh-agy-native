#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { DatabaseSync } from 'node:sqlite';

/** Mirrors the real `agy`: `<--gemini-dir>/antigravity-cli`, else `$AGY_STATE_DIR` (offline tests). */
function fakeStateDir() {
  const i = process.argv.indexOf('--gemini-dir');
  if (i >= 0 && process.argv[i + 1]) return path.join(path.resolve(process.argv[i + 1]), 'antigravity-cli');
  return process.env.AGY_STATE_DIR?.trim() || undefined;
}

function initFakeTrajectoryDb(sessionId) {
  const stateDir = fakeStateDir();
  if (!stateDir) return;
  const convDir = path.join(stateDir, 'conversations');
  fs.mkdirSync(convDir, { recursive: true });
  const dbPath = path.join(convDir, `${sessionId}.db`);
  const db = new DatabaseSync(dbPath);
  try {
    db.exec(`
      CREATE TABLE IF NOT EXISTS trajectory_meta (
        trajectory_id text PRIMARY KEY,
        cascade_id text,
        trajectory_type integer,
        source integer
      );
      CREATE TABLE IF NOT EXISTS steps (
        idx integer PRIMARY KEY,
        step_type integer NOT NULL DEFAULT 0,
        status integer NOT NULL DEFAULT 0,
        has_subtrajectory numeric NOT NULL DEFAULT false,
        metadata blob,
        error_details blob,
        permissions blob,
        task_details blob,
        render_info blob,
        step_payload blob,
        step_format integer NOT NULL DEFAULT 0
      );
    `);
    db.prepare(
      'INSERT OR REPLACE INTO trajectory_meta (trajectory_id, cascade_id, trajectory_type, source) VALUES (?, ?, 4, 17)',
    ).run(randomUUID(), sessionId);
    // Per-session companions and shared files the real CLI writes next to the trajectory.
    fs.mkdirSync(path.join(stateDir, 'brain', sessionId), { recursive: true });
    fs.writeFileSync(path.join(stateDir, 'brain', sessionId, 'summary.pb'), 'brain');
    fs.mkdirSync(path.join(stateDir, 'annotations'), { recursive: true });
    fs.writeFileSync(path.join(stateDir, 'annotations', `${sessionId}.pbtxt`), 'annotation');
    fs.mkdirSync(path.join(stateDir, 'implicit'), { recursive: true });
    fs.writeFileSync(path.join(stateDir, 'implicit', `${randomUUID()}.pb`), 'implicit');
  } finally {
    db.close();
  }
  for (const shared of ['conversation_summaries.db', `log/acp-worker-${process.pid}.log`]) {
    const file = path.join(stateDir, shared);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    if (!fs.existsSync(file)) fs.writeFileSync(file, 'shared');
  }
}

function readFakeTrajectoryDbSteps(sessionId) {
  const stateDir = fakeStateDir();
  if (!stateDir) return undefined;
  const dbPath = path.join(stateDir, 'conversations', `${sessionId}.db`);
  if (!fs.existsSync(dbPath)) return undefined;
  const db = new DatabaseSync(dbPath);
  try {
    return db.prepare('SELECT idx, step_type, status, step_payload FROM steps ORDER BY idx ASC').all();
  } finally {
    db.close();
  }
}

function appendFakeDbStep(sessionId, stepType, status, payloadBuf) {
  const stateDir = fakeStateDir();
  if (!stateDir) return;
  const dbPath = path.join(stateDir, 'conversations', `${sessionId}.db`);
  if (!fs.existsSync(dbPath)) return;
  const db = new DatabaseSync(dbPath);
  try {
    db.exec('PRAGMA busy_timeout = 3000;');
    const row = db.prepare('SELECT COALESCE(MAX(idx), -1) + 1 AS nextIdx FROM steps').get();
    const nextIdx = row.nextIdx;
    db.prepare(
      'INSERT INTO steps (idx, step_type, status, has_subtrajectory, step_payload, step_format) VALUES (?, ?, ?, 0, ?, 0)',
    ).run(nextIdx, stepType, status, payloadBuf ?? Buffer.alloc(0));
  } finally {
    db.close();
  }
}

function fakeToolCallPlannerPayload() {
  // Minimal valid protobuf: field 20 (bytes) -> field 7 (bytes) = "tc"
  const inner = Buffer.from([0x3a, 0x02, 0x74, 0x63]);
  return Buffer.concat([Buffer.from([0xa2, 0x01, inner.length]), inner]);
}

function fakeTextPlannerPayload(text) {
  const txt = Buffer.from(text, 'utf8');
  const inner = Buffer.concat([Buffer.from([0x0a, txt.length]), txt]);
  return Buffer.concat([Buffer.from([0xa2, 0x01, inner.length]), inner]);
}

if (process.argv.includes('--help')) {
  console.log('  --process-per-session  Isolate session workers');
  process.exit(0);
}

// With a `slow-exit` flag file the host parks on SIGTERM until `release-exit-<pid>` appears, so
// a test can interleave a host shutdown with new requests deterministically.
process.on('SIGTERM', () => {
  if (!fs.existsSync('slow-exit')) process.exit(0);
  const release = `release-exit-${process.pid}`;
  const timer = setInterval(() => {
    if (fs.existsSync(release)) {
      clearInterval(timer);
      process.exit(0);
    }
  }, 10);
});

const rl = createInterface({ input: process.stdin });
const sessions = new Map();
const createdInThisProcess = new Set();
let sessionCounter = 0;

function send(obj) {
  process.stdout.write(JSON.stringify({ jsonrpc: '2.0', ...obj }) + '\n');
}

async function callMcp(mcpServer, method, params, signal) {
  const headers = { 'content-type': 'application/json' };
  for (const h of mcpServer.headers ?? []) {
    headers[h.name] = h.value;
  }
  const resp = await fetch(mcpServer.url, {
    method: 'POST',
    headers,
    signal,
    body: JSON.stringify({ jsonrpc: '2.0', id: Math.floor(Math.random() * 1e6), method, params }),
  });
  return resp.json();
}

const permissions = new Map();
let permissionSeq = 0;
function permission(sessionId, name, rawInput) {
  const id = `perm-${++permissionSeq}`;
  return new Promise(resolve => {
    permissions.set(id, resolve);
    send({ id, method: 'session/request_permission', params: {
      sessionId, toolCall: { name, ...(rawInput ? { rawInput } : {}) },
      options: ['allow_once', 'reject_once'].map(kind => ({ kind, optionId: kind })),
    } });
  });
}

rl.on('line', async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (permissions.has(msg.id)) {
    permissions.get(msg.id)(msg.result.outcome.optionId);
    permissions.delete(msg.id);
    return;
  }
  if (msg.method === 'initialize') {
    send({
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentInfo: { name: 'fake-agy', version: '0.0.0-fake' },
        agentCapabilities: {
          loadSession: true,
          promptCapabilities: { image: true },
          // A `no-resume` flag file models a host without session/resume (fallback to session/load).
          sessionCapabilities: { load: {}, ...(fs.existsSync('no-resume') ? {} : { resume: {} }), close: {} },
          _meta: { antigravity: { tier: true, systemPrompt: { append: true } } },
        },
      },
    });
    return;
  }

  if (msg.method?.startsWith('session/') && fs.existsSync('catalog.json')) {
    fs.appendFileSync('rpc.log', `${msg.method}:${msg.params?.modelId ?? ''}\n`);
  }
  // A `garbage-frame` flag makes the next prompt answer with a non-JSON line and then stay alive,
  // so only the adapter can reap this process.
  if (msg.method === 'session/prompt' && fs.existsSync('garbage-frame')) {
    fs.unlinkSync('garbage-frame');
    process.stdout.write('this is not an ACP frame\n');
    return;
  }
  // A `crash-after-frame` flag kills the host on the next prompt while a detached grandchild that
  // inherited its stdout pipe holds the JSON-RPC error frame back until `release-crash-frame`
  // appears, i.e. until after the adapter has seen this host's 'exit'.
  if (msg.method === 'session/prompt' && fs.existsSync('crash-after-frame')) {
    fs.unlinkSync('crash-after-frame');
    const frame = JSON.stringify({
      jsonrpc: '2.0', id: msg.id, error: { code: -32000, message: 'CRASH_AFTER_FRAME_MARKER: worker died mid-turn' },
    }) + '\n';
    spawn(process.execPath, ['--input-type=module', '-e', `
      import fs from 'node:fs';
      const deadline = Date.now() + 10000;
      const timer = setInterval(() => {
        const released = fs.existsSync('release-crash-frame');
        if (!released && Date.now() < deadline) return;
        clearInterval(timer);
        if (released) process.stdout.write(${JSON.stringify(frame)});
      }, 10);
    `], { stdio: ['ignore', 'inherit', 'inherit'], detached: true }).unref();
    process.exit(1);
    return;
  }
  if (msg.method === 'session/new') {
    const meta = msg.params?._meta?.antigravity ?? {};
    // One-shot session/new failure injectors (consumed on first use).
    if (fs.existsSync('fail-new-fork-exec')) {
      fs.unlinkSync('fail-new-fork-exec');
      send({ id: msg.id, error: { code: -32603, message: 'Failed to start a Antigravity process for the session: starting worker: fork/exec /home/u/.local/bin/agy.1734567890.old: no such file or directory' } });
      return;
    }
    if (fs.existsSync('fail-new-lsp')) {
      fs.unlinkSync('fail-new-lsp');
      send({ id: msg.id, error: { code: -32603, message: 'Failed to start Antigravity: language server failed to start: must not be absolute: /tmp/x' } });
      return;
    }
    if (msg.params.mcpServers?.length && !process.argv.includes('--process-per-session')) {
      send({ id: msg.id, error: { code: -32602, message: 'Missing per-session HTTP MCP worker' } });
      return;
    }
    if (meta.excludeDefaultComponents === true) {
      send({
        id: msg.id,
        error: { code: -32001, message: 'TOS violation hazard: excludeDefaultComponents must not be true' },
      });
      return;
    }
    if (meta.systemPrompt !== undefined) {
      send({
        id: msg.id,
        error: { code: -32002, message: 'WAF 429 hazard: systemPrompt must never mutate official systemInstruction' },
      });
      return;
    }
    const sessionId = `fake-sess-${process.pid}-${++sessionCounter}`;
    createdInThisProcess.add(sessionId);
    initFakeTrajectoryDb(sessionId);
    sessions.set(sessionId, {
      mcpServer: msg.params?.mcpServers?.[0],
      modelId: 'gemini-4-carbon-medium',
      prompts: 0,
      dbSteps: [],
    });
    send({
      id: msg.id,
      result: {
        sessionId,
        models: {
          currentModelId: 'gemini-4-carbon-medium',
          availableModels: fs.existsSync('catalog.json') ? JSON.parse(fs.readFileSync('catalog.json', 'utf8')) : [
            { modelId: 'gemini-4-carbon-medium', name: 'Gemini 4 Carbon (Medium)' },
            { modelId: 'gemini-4-carbon-high', name: 'Gemini 4 Carbon (High)' },
            { modelId: 'gemini-4-hydrogen-xhigh', name: 'Gemini 4 Hydrogen (XHigh)' },
            { modelId: 'gemini-4-hydrogen-high', name: 'Gemini 4 Hydrogen (High)' },
          ],
        },
        _meta: {
          antigravity: {
            tier: { name: 'Google AI Ultra', id: 'ultra-tier' },
          },
        },
      },
    });
    return;
  }

  if (msg.method === 'session/load' || msg.method === 'session/resume') {
    const sessionId = msg.params.sessionId;
    // One-shot attach failure injectors (consumed on first use).
    const failFlag = msg.method === 'session/resume' ? 'fail-resume' : 'fail-load';
    if (fs.existsSync(failFlag)) {
      fs.unlinkSync(failFlag);
      send({ id: msg.id, error: { code: -32000, message: 'No saved session' } });
      return;
    }
    // The crash scenario saves one pre-crash session; newly created sessions in this process can always load.
    if (
      fs.existsSync('saved-session') &&
      !createdInThisProcess.has(sessionId) &&
      fs.readFileSync('saved-session', 'utf8') !== sessionId
    ) {
      send({ id: msg.id, error: { code: -32000, message: 'No saved session' } });
      return;
    }
    const existing = sessions.get(sessionId);
    const loadedDbSteps = readFakeTrajectoryDbSteps(sessionId) ?? existing?.dbSteps ?? [];
    sessions.set(sessionId, {
      mcpServer: msg.params?.mcpServers?.[0] ?? existing?.mcpServer,
      modelId: existing?.modelId ?? 'gemini-4-carbon-medium',
      prompts: existing?.prompts ?? 1,
      dbSteps: loadedDbSteps,
    });
    // `session/load` replays history; `session/resume` attaches without replaying anything.
    if (msg.method === 'session/load') {
      send({ method: 'session/update', params: { sessionId, update: {
        sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'historical load event' },
      } } });
    }
    send({ id: msg.id, result: {} });
    return;
  }

  if (msg.method === 'session/set_model') {
    const sess = sessions.get(msg.params.sessionId);
    if (sess) sess.modelId = msg.params.modelId;
    send({ id: msg.id, result: {} });
    return;
  }

  if (msg.method === 'session/cancel') {
    const sess = sessions.get(msg.params.sessionId);
    if (sess) sess.cancelled = true;
    return;
  }

  if (msg.method === 'session/close') {
    sessions.delete(msg.params.sessionId);
    // Optional slow acknowledgement: a teardown may still be waiting for this reply while
    // the next turn already wants its own session.
    if (fs.existsSync('slow-close')) await new Promise((r) => setTimeout(r, 300));
    send({ id: msg.id, result: {} });
    if (fs.existsSync('catalog.json')) fs.appendFileSync('rpc.log', 'ack/session-close\n');
    return;
  }

  if (msg.method === 'session/prompt') {
    const { sessionId, prompt } = msg.params;
    const sess = sessions.get(sessionId);
    if (!sess) {
      send({ id: msg.id, error: { code: -32000, message: `unknown session ${sessionId}` } });
      return;
    }
    sess.cancelled = false;
    sess.prompts += 1;

    const textJoined = prompt
      .filter((p) => p.type === 'text')
      .map((p) => p.text)
      .join('\n');
    const imagePart = prompt.find((p) => p.type === 'image');

    // agy 1.6.4 cadence (measured, see docs/designs/agy-native-fork-refactor.md §7): the prompt opens
    // with a window announcement that carries no turn usage, and after every model call a
    // `usage_update` carries that step's own `used` plus the running `_meta.antigravity.turnUsage`
    // total over the whole prompt. The final PromptResponse.usage equals the last running total.
    const usageUpdate = (used, turnUsage) =>
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'usage_update',
            used,
            size: 1048576,
            ...(turnUsage ? { _meta: { antigravity: { turnUsage } } } : {}),
          },
        },
      });
    const finishWithUsage = (usage) => {
      usageUpdate(usage.totalTokens, usage);
      send({ id: msg.id, result: { stopReason: 'end_turn', usage } });
    };
    usageUpdate(0, undefined);

    if (!textJoined.includes('CALL_SPARSE_USAGE_LOOP')) {
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_thought_chunk',
            content: { type: 'text', text: 'Thinking step...' },
          },
        },
      });
    }

    if (textJoined.includes('INSPECT_DB_TRAJECTORY')) {
      const types = (sess.dbSteps ?? []).map((r) => r.step_type).join(',');
      const mcpToolsList = sess.mcpServer
        ? (await callMcp(sess.mcpServer, 'tools/list', {})).result.tools.map((t) => t.name).join(',')
        : '';
      const out = JSON.stringify({
        sessionId,
        dbStepTypes: types,
        dbStepCount: (sess.dbSteps ?? []).length,
        hasHistoryTagInPrompt: textJoined.includes('<conversation_history>'),
        promptBytes: Buffer.byteLength(textJoined, 'utf8'),
        mcpTools: mcpToolsList,
        promptText: textJoined,
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: out } },
        },
      });
      send({ id: msg.id, result: { stopReason: 'end_turn' } });
      return;
    }

    if (textJoined.includes('INSPECT_CURRENT_INPUT')) {
      const current = textJoined.split('<current_input>').at(-1);
      send({ method: 'session/update', params: { sessionId, update: {
        sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: current },
      } } });
      send({ id: msg.id, result: { stopReason: 'end_turn' } });
      return;
    }
    if (textJoined.includes('SAVE_FOR_LOAD') && !fs.existsSync('saved-session')) fs.writeFileSync('saved-session', sessionId);
    if (textJoined.includes('EXIT_FIXTURE_PROCESS')) process.exit(24);
    const member = /CALL_PTC_MEMBER_(\d+)/.exec(textJoined)?.[1];
    if (member !== undefined) {
      const [own, foreign, unknown] = await Promise.all([
        permission(sessionId, `mcp_dsh_member_${member}`),
        permission(sessionId, `mcp_dsh_member_${Number(member) + 1}`),
        permission('missing-session', 'mcp_dsh_run_code'),
      ]);
      const route = createHash('sha256').update(sess.mcpServer.url).digest('hex').slice(0, 16);
      const reply = await callMcp(sess.mcpServer, 'tools/call', {
        name: 'run_code', arguments: { member, route, pid: process.pid, own, foreign, unknown },
      });
      send({ method: 'session/update', params: { sessionId, update: {
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: `member=${member} result=${reply.result.content[0].text} active=${sessions.size}` },
      } } });
      send({ id: msg.id, result: { stopReason: 'end_turn' } });
      return;
    }

    if (textJoined.includes('WAIT_UNTIL_CANCELLED')) {
      // Simulate real agy writing a USER_INPUT step and a CANCELED (status=6) step when aborted
      appendFakeDbStep(sessionId, 14, 3, Buffer.from(textJoined, 'utf8'));
      for (let i = 0; i < 40 && !sess.cancelled; i++) {
        await new Promise((r) => setTimeout(r, 25));
      }
      appendFakeDbStep(sessionId, 15, 6, fakeTextPlannerPayload('aborted'));
      send({ id: msg.id, result: { stopReason: 'cancelled' } });
      return;
    }

    if (textJoined.includes('REFUSAL_FINAL')) {
      send({ id: msg.id, result: { stopReason: 'refusal' } });
      return;
    }
    if (textJoined.includes('UNKNOWN_STOP_FINAL')) {
      send({ id: msg.id, result: { stopReason: 'weird_future_reason' } });
      return;
    }
    if (textJoined.includes('PERMISSION_READ_FILE')) {
      // Native built-in read_file asking to read an audio file: the audio bypass is gone,
      // so the adapter must answer on its own (no DSH tool owns `read_file`).
      const outcome = await permission(sessionId, 'read_file', { Path: '/tmp/user-voice.wav' });
      send({ method: 'session/update', params: { sessionId, update: {
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: `read_file=${outcome}` },
      } } });
      send({ id: msg.id, result: { stopReason: 'end_turn' } });
      return;
    }
    if (textJoined.includes('CALL_TOOL_DISCONNECT') && sess.mcpServer) {
      // Issue a tools/call and drop the HTTP connection before the bridge can answer,
      // then carry on as agy would once it notices the MCP connection died.
      const ac = new AbortController();
      setTimeout(() => ac.abort(), 80);
      await callMcp(sess.mcpServer, 'tools/call', {
        name: 'get_left',
        arguments: { q: 'will-disconnect' },
      }, ac.signal).catch(() => null);
      await new Promise((resolve) => setTimeout(resolve, 120));
      send({ method: 'session/update', params: { sessionId, update: {
        sessionUpdate: 'agent_message_chunk',
        content: { type: 'text', text: 'disconnected-and-continued' },
      } } });
      send({ id: msg.id, result: { stopReason: 'end_turn' } });
      return;
    }

    if (textJoined.includes('CALL_TOOL_THEN_ABORT') && sess.mcpServer) {
      appendFakeDbStep(sessionId, 14, 3, Buffer.from(textJoined, 'utf8'));
      appendFakeDbStep(sessionId, 15, 3, fakeToolCallPlannerPayload());
      const r1 = await callMcp(sess.mcpServer, 'tools/call', {
        name: 'get_left',
        arguments: { q: 'turn18-step6' },
      });
      if (sess.cancelled || r1?.error || !r1?.result) {
        appendFakeDbStep(sessionId, 132, 6, Buffer.from('canceled', 'utf8'));
        send({ id: msg.id, result: { stopReason: 'cancelled' } });
        return;
      }
      // Step 6 succeeded in agy DB (status=3 DONE)
      appendFakeDbStep(sessionId, 132, 3, Buffer.from(r1.result.content[0].text, 'utf8'));
      // Step 7 starts tool calls and holds until user aborts -> writes orphaned tool planner + status=6 MCP_TOOL
      appendFakeDbStep(sessionId, 15, 3, fakeToolCallPlannerPayload());
      for (let i = 0; i < 40 && !sess.cancelled; i++) {
        await new Promise((r) => setTimeout(r, 25));
      }
      appendFakeDbStep(sessionId, 132, 6, Buffer.from('canceled-step7', 'utf8'));
      send({ id: msg.id, result: { stopReason: 'cancelled' } });
      return;
    }

    if (textJoined.includes('ALWAYS_WHITESPACE_FINAL') || sess.alwaysWhitespace) {
      sess.alwaysWhitespace = true;
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: '\n' } },
        },
      });
      finishWithUsage({
        inputTokens: 100,
        outputTokens: 20,
        cachedReadTokens: 1000,
        cachedWriteTokens: 0,
        thoughtTokens: 15,
        totalTokens: 1120,
      });
      return;
    }

    if (
      textJoined.includes('Your previous response contained no visible text output') &&
      sess.pendingEmptyRecovery
    ) {
      const recovered = sess.pendingEmptyRecovery;
      sess.pendingEmptyRecovery = undefined;
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: `${recovered}:Turn=${sess.prompts}:Session=${sessionId}` },
          },
        },
      });
      finishWithUsage({
        inputTokens: 500,
        outputTokens: 300,
        cachedReadTokens: 144_500,
        cachedWriteTokens: 0,
        thoughtTokens: 100,
        totalTokens: 145_300,
      });
      return;
    }

    if (
      textJoined.includes('CALL_TOOL_THEN_WHITESPACE_FINAL') &&
      !textJoined.includes('<conversation_history>') &&
      sess.mcpServer
    ) {
      usageUpdate(150_000, {
        inputTokens: 9_000, outputTokens: 3_500, cachedReadTokens: 137_500, cachedWriteTokens: 0, thoughtTokens: 3_000, totalTokens: 150_000,
      });
      const r1 = await callMcp(sess.mcpServer, 'tools/call', {
        name: 'get_left',
        arguments: { q: 'step-1' },
      });
      if (sess.cancelled || r1?.error || !r1?.result) {
        send({ id: msg.id, result: { stopReason: 'cancelled' } });
        return;
      }
      // Simulate Turn 17 bug: stream interrupted notice + reasoning + "\n" only + end_turn!
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: {
              type: 'text',
              text: '\n⚠ The stream was interrupted. Please continue the task you were working on.\n',
            },
          },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_thought_chunk',
            content: { type: 'text', text: 'Synthesized all tool outputs.' },
          },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: '\n' },
          },
        },
      });
      sess.pendingEmptyRecovery = `Recovered(${r1.result.content[0].text})`;
      finishWithUsage({
        inputTokens: 10_000,
        outputTokens: 4_236,
        cachedReadTokens: 144_516,
        cachedWriteTokens: 0,
        thoughtTokens: 3_322,
        totalTokens: 158_752,
      });
      return;
    }

    if (textJoined.includes('SIMULATE_UPSTREAM_429')) {
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: {
              type: 'text',
              text: '\n⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).\n',
            },
          },
        },
      });
      await new Promise((r) => setTimeout(r, 80));
      if (!sess.cancelled) {
        send({
          method: 'session/update',
          params: {
            sessionId,
            update: {
              sessionUpdate: 'agent_message_chunk',
              content: {
                type: 'text',
                text: '\n⚠ API error (attempt 2): SHOULD_NEVER_REACH_ATTEMPT_2\n',
              },
            },
          },
        });
      }
      send({ id: msg.id, result: { stopReason: sess.cancelled ? 'cancelled' : 'end_turn' } });
      return;
    }

    if (
      textJoined.includes('CALL_PARALLEL_TOOLS') &&
      !textJoined.includes('<conversation_history>') &&
      sess.mcpServer
    ) {
      // Fire 2 concurrent MCP tools/call requests within 5ms!
      usageUpdate(1025, {
        inputTokens: 700, outputTokens: 25, cachedReadTokens: 300, cachedWriteTokens: 0, thoughtTokens: 8, totalTokens: 1025,
      });
      const [r1, r2] = await Promise.all([
        callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_left',
          arguments: { q: 'L', toolSummary: 'left' },
        }),
        callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_right',
          arguments: { q: 'R', toolSummary: 'right' },
        }),
      ]);
      if (sess.cancelled || r1?.error || r2?.error || !r1?.result || !r2?.result) {
        send({ id: msg.id, result: { stopReason: 'cancelled' } });
        return;
      }
      const combined = `${r1.result.content[0].text}+${r2.result.content[0].text}`;
      usageUpdate(425, {
        inputTokens: 1000, outputTokens: 50, cachedReadTokens: 400, cachedWriteTokens: 0, thoughtTokens: 15, totalTokens: 1450,
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: `Combined=${combined}` },
          },
        },
      });
    } else if (
      textJoined.includes('CALL_STRAGGLER_TOOLS') &&
      !textJoined.includes('<conversation_history>') &&
      sess.mcpServer
    ) {
      // Fire call 1 at 0ms and call 2 at 55ms (crossing the 20ms batchWindowMs boundary)
      usageUpdate(1025, {
        inputTokens: 700, outputTokens: 25, cachedReadTokens: 300, cachedWriteTokens: 0, thoughtTokens: 8, totalTokens: 1025,
      });
      const p1 = callMcp(sess.mcpServer, 'tools/call', {
        name: 'get_left',
        arguments: { q: 'FIRST' },
      });
      const p2 = new Promise((r) => setTimeout(r, 55)).then(() =>
        callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_right',
          arguments: { q: 'LATE' },
        }),
      );
      const [r1, r2] = await Promise.all([p1, p2]);
      if (sess.cancelled || r1?.error || r2?.error || !r1?.result || !r2?.result) {
        send({ id: msg.id, result: { stopReason: 'cancelled' } });
        return;
      }
      const c2Summary = r2.result.content
        .map((item) => (item.type === 'image' ? `[mcp-img:${item.mimeType}:${item.data.length}]` : item.text))
        .join('|BLOCK|');
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: {
              type: 'text',
              text: `Straggler=${sessionId}:T${sess.prompts}:${r1.result.content[0].text}+${c2Summary}`,
            },
          },
        },
      });
    } else if (textJoined.includes('CALL_SIX_STEP_LOOP') && sess.mcpServer) {
      // 5 sequential tool steps + final step 6: every step costs the same ~180k prompt, so the
      // running total crosses the 1M window while no single step exceeds 18% of it.
      const stepUsage = (i) => ({
        inputTokens: 2_000 * i,
        outputTokens: 600 * i,
        cachedReadTokens: 178_000 * i,
        cachedWriteTokens: 0,
        thoughtTokens: 200 * i,
        totalTokens: 180_600 * i,
      });
      for (let i = 1; i <= 5; i++) {
        usageUpdate(180_600, stepUsage(i));
        const r = await callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_left',
          arguments: { q: `step-${i}` },
        });
        if (sess.cancelled || r?.error || !r?.result) {
          send({ id: msg.id, result: { stopReason: 'cancelled' } });
          return;
        }
      }
      const finalUsage = stepUsage(6);
      usageUpdate(180_600, finalUsage);
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: 'Six-step loop complete' },
          },
        },
      });
      send({ id: msg.id, result: { stopReason: 'end_turn', usage: finalUsage } });
      return;
    } else if (textJoined.includes('CALL_SPARSE_USAGE_LOOP') && sess.mcpServer) {
      // Simulate 3 tool steps where `agy` omits every `turnUsage` frame: only PromptResponse.usage is
      // authoritative, so the adapter must report that once and estimate nothing in between.
      for (let i = 1; i <= 3; i++) {
        send({
          method: 'session/update',
          params: {
            sessionId,
            update: {
              sessionUpdate: 'agent_thought_chunk',
              content: { type: 'text', text: `Sparse thinking ${i}...` },
            },
          },
        });
        const r = await callMcp(sess.mcpServer, 'tools/call', {
          name: 'get_left',
          arguments: { q: `sparse-${i}` },
        });
        if (sess.cancelled || r?.error || !r?.result) {
          send({ id: msg.id, result: { stopReason: 'cancelled' } });
          return;
        }
      }
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'usage_update', used: 8_800, size: 1048576 },
        },
      });
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: 'Sparse loop complete' },
          },
        },
      });
      send({
        id: msg.id,
        result: {
          stopReason: 'end_turn',
          usage: {
            inputTokens: 8_200,
            outputTokens: 450,
            cachedReadTokens: 16_500,
            cachedWriteTokens: 0,
            thoughtTokens: 200,
            totalTokens: 25_150,
          },
        },
      });
      return;
    } else {
      appendFakeDbStep(sessionId, 14, 3, Buffer.from(textJoined, 'utf8'));
      const imgTag = imagePart ? ` [img:${imagePart.mimeType}:${imagePart.data.length}]` : '';
      const dbText = (sess.dbSteps ?? [])
        .map((r) => (r.step_payload ? Buffer.from(r.step_payload).toString('utf8') : ''))
        .join('\n');
      const echoTag =
        textJoined.includes('ECHO_PROMPT') || dbText.includes('ECHO_PROMPT')
          ? ` Prompt=${JSON.stringify(textJoined)}${dbText ? ` DbText=${JSON.stringify(dbText)}` : ''}`
          : '';
      const replyText = `Session=${sessionId} Turn=${sess.prompts} Model=${sess.modelId}${imgTag}${echoTag}`;
      appendFakeDbStep(sessionId, 15, 3, fakeTextPlannerPayload('ok'));
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: {
              type: 'text',
              text: replyText,
            },
          },
        },
      });
    }

    finishWithUsage({
      inputTokens: 1000,
      outputTokens: 50,
      cachedReadTokens: 400,
      cachedWriteTokens: 0,
      thoughtTokens: 15,
      totalTokens: 1450,
    });
  }
});
