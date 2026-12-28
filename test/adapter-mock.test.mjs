import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { AgyAcpAdapter, AgyModelCatalog, LoopbackMcpBridge, SessionRuntime, resolveAgyAcpConfig } from '../dist/core.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FAKE_AGY_PATH = path.join(__dirname, 'fixtures', 'fake-agy.mjs');
fs.chmodSync(FAKE_AGY_PATH, 0o755);

const SUITE_AGY_STATE_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-suite-state-'));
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

async function collectChunks(iterable) {
  const chunks = [];
  for await (const chunk of iterable) {
    chunks.push(chunk);
  }
  return chunks;
}
/** Trajectory files of one fake-agy session that still exist under the suite state dir. */
const sessionFiles = sessionId =>
  [`conversations/${sessionId}.db`, `brain/${sessionId}`, `annotations/${sessionId}.pbtxt`]
    .map(rel => path.join(SUITE_AGY_STATE_DIR, rel))
    .filter(file => fs.existsSync(file));

test('AgyAcpAdapter streams reasoning, parallel tool-calls, warm continuation, images, and isolates aux calls', async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-adapter-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    poolSize: 2,
    batchWindowMs: 30,
  });

  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    loadImage: async (ref) => ({
      base64: Buffer.from(`PIXELS:${ref.attachmentId}`).toString('base64'),
      mimeType: ref.mediaType,
    }),
  });

  try {
    const models = await adapter.listModels('agy-acp');
    assert.equal(models.length, 2);
    assert.equal(models[0].id, 'gemini-4-carbon');
    assert.equal(models[1].id, 'gemini-4-hydrogen');

    const resolvedHydrogen = await adapter.resolveModel('agy-acp', 'gemini-4-hydrogen');
    assert.deepEqual(
      resolvedHydrogen.reasoning?.efforts.map((e) => e.id),
      ['high', 'xhigh'],
    );

    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
      { name: 'get_right', description: 'Right', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];

    // Step 1: User triggers parallel tool calls
    const user1 = {
      id: 'u1',
      role: 'user',
      content: [{ type: 'text', text: 'Please CALL_PARALLEL_TOOLS now' }],
      source: { kind: 'user' },
    };

    const step1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'high',
        sessionId: 'dsh-sess-1',
        messages: [user1],
        tools,
      }),
    );

    const step1Finish = step1Chunks.find((c) => c.type === 'finish');
    assert.equal(step1Finish?.reason.kind, 'tool-calls');

    const toolBlocks = step1Chunks
      .filter((c) => c.type === 'block-end' && c.block.type === 'tool-call')
      .map((c) => c.block);
    assert.equal(toolBlocks.length, 2, 'Both parallel tools coalesced into single DSH turn');
    assert.equal(toolBlocks[0].arguments, '{"q":"L"}', 'toolSummary stripped cleanly');
    assert.equal(toolBlocks[1].arguments, '{"q":"R"}', 'toolSummary stripped cleanly');

    const reasoningEnd = step1Chunks.find(
      (c) => c.type === 'block-end' && c.block.type === 'reasoning',
    );
    assert.equal(reasoningEnd?.block.text, 'Thinking step...');

    // Step 2: DSH returns both ToolResultMessages -> warm worker resolves MCP calls & finishes
    const asstToolMsg = {
      id: 'a1',
      role: 'assistant',
      content: toolBlocks,
      source: {
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        replayState: step1Finish.replayState,
      },
    };
    const toolRes1 = {
      id: 't1',
      role: 'tool',
      toolCallId: toolBlocks[0].id,
      content: [{ type: 'text', text: 'ALPHA' }],
      source: { kind: 'tool' },
    };
    const toolRes2 = {
      id: 't2',
      role: 'tool',
      toolCallId: toolBlocks[1].id,
      content: [{ type: 'text', text: 'BETA' }],
      source: { kind: 'tool' },
    };

    const step2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'high',
        sessionId: 'dsh-sess-1',
        messages: [user1, asstToolMsg, toolRes1, toolRes2],
        tools,
      }),
    );

    const step2Text = step2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text');
    assert.equal(step2Text?.block.text, 'Combined=ALPHA+BETA');

    const step1Usage = step1Chunks.find((c) => c.type === 'usage');
    const step2Usage = step2Chunks.find((c) => c.type === 'usage');
    assert.ok(step1Usage, 'The tool-calling step reports its own usage from the first turnUsage frame');
    assert.ok(step2Usage, 'The answering step reports the difference to the previous running total');
    assert.equal(step1Usage.usage.totalTokens, 1025);
    assert.equal(step2Usage.usage.totalTokens, 425);
    assert.equal(step1Usage.usage.inputTokens + step2Usage.usage.inputTokens, 1000);
    assert.equal(step1Usage.usage.outputTokens + step2Usage.usage.outputTokens, 50);
    assert.equal((step1Usage.usage.cacheReadTokens ?? 0) + (step2Usage.usage.cacheReadTokens ?? 0), 400);
    assert.equal(step1Usage.usage.totalTokens + step2Usage.usage.totalTokens, 1450);
    assert.equal(
      (step1Usage.usage.reasoningTokens ?? 0) + (step2Usage.usage.reasoningTokens ?? 0),
      15,
    );
    assert.ok(
      step2Usage.usage.inputTokens + (step2Usage.usage.cacheReadTokens ?? 0) < 1000,
      'Final step prompt pressure reflects step 2 alone rather than step1+step2 sum',
    );

    const step2Finish = step2Chunks.find((c) => c.type === 'finish');
    assert.equal(step2Finish?.reason.kind, 'stop');
    const firstSessionId = step2Finish.replayState.response.acpSessionId;

    // Auxiliary call (e.g. session-title) must NOT disturb `firstSessionId` or inject MCP guidelines!
    const auxChunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        purpose: 'session-title',
        messages: [{ role: 'user', content: [{ type: 'text', text: 'Generate title ECHO_PROMPT' }] }],
      }),
    );
    const auxFinish = auxChunks.find((c) => c.type === 'finish');
    assert.notEqual(auxFinish.replayState.response.acpSessionId, firstSessionId);
    const auxText = auxChunks.find((c) => c.type === 'block-end' && c.block.type === 'text');
    assert.ok(auxText);
    assert.doesNotMatch(auxText.block.text, /<workspace_guidelines>/);

    // Turn 2 on `dsh-sess-1` with multimodal ImageBlock reuses warm `firstSessionId` (Turn=2)!
    const asstFinal1 = {
      id: 'a2',
      role: 'assistant',
      content: [step2Text.block],
      source: {
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        replayState: step2Finish.replayState,
      },
    };
    const user2WithImage = {
      id: 'u2',
      role: 'user',
      content: [
        { type: 'text', text: 'Inspect this screenshot' },
        {
          type: 'image',
          attachment: {
            attachmentId: 'img-99',
            mediaType: 'image/png',
            bytes: 128,
            width: 100,
            height: 80,
          },
        },
      ],
      source: { kind: 'user' },
    };

    const turn2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-hydrogen',
        reasoningEffort: 'xhigh',
        sessionId: 'dsh-sess-1',
        messages: [user1, asstToolMsg, toolRes1, toolRes2, asstFinal1, user2WithImage],
        tools,
      }),
    );

    const turn2Text = turn2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text');
    assert.match(
      turn2Text.block.text,
      new RegExp(`Session=${firstSessionId} Turn=2 Model=gemini-4-hydrogen-xhigh \\[img:image/png:`),
    );

    // 4. Verify upstream 429 circuit breaker trips immediately on attempt 1, cancels agy, and throws non-retryable QUOTA error
    const leakedText = [];
    await assert.rejects(
      async () => {
        for await (const chunk of adapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          system: 'You are an AI agent powered by DeepSeek Harness.\nFollow workspace rules.',
          messages: [
            {
              id: 'u-429',
              role: 'user',
              content: [{ type: 'text', text: 'SIMULATE_UPSTREAM_429' }],
              source: { kind: 'user' },
            },
          ],
        })) {
          if (chunk.type === 'text-delta') leakedText.push(chunk.text);
        }
      },
      (err) => {
        assert.equal(err.code, 'QUOTA');
        assert.match(err.message, /circuit breaker tripped on attempt 1/);
        return true;
      },
    );
    assert.deepEqual(leakedText, [], 'In-band 429 banner must never leak as assistant text');
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('AgyAcpAdapter resets ACP session on prefix compaction (between turns and mid-turn) without regressing Context OS warm reuse', async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-compaction-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    poolSize: 1,
    batchWindowMs: 25,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  const tools = [
    { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    { name: 'get_right', description: 'Right', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
  ];

  try {
    await adapter.listModels('agy-acp');

    const devV1 = {
      id: 'dev-ctx',
      role: 'developer',
      content: [{ type: 'text', text: 'CTX_OS_STATE_V1' }],
      source: { kind: 'developer' },
    };
    const u1 = {
      id: 'u1',
      role: 'user',
      content: [{ type: 'text', text: 'DROPPED_SECRET_TURN_1' }],
      source: { kind: 'user' },
    };

    // Turn 1: cold start
    const t1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-compact-1',
        messages: [devV1, u1],
        tools,
      }),
    );
    const t1Text = t1Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text');
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    const sess1 = t1Finish.replayState.response.acpSessionId;
    assert.ok(t1Finish.replayState.response.historyPrefixDigest, 'Turn 1 must persist historyPrefixDigest');

    const a1 = {
      id: 'a1',
      role: 'assistant',
      content: [t1Text.block],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };

    // Turn 2: Appending new developer/context updates at the tail stays on warm sess1 (Turn=2)
    const devTailUpdate = {
      id: 'dev-ctx-2',
      role: 'developer',
      content: [{ type: 'text', text: 'CTX_OS_STATE_V2_APPENDED' }],
      source: { kind: 'developer' },
    };
    const u2 = {
      id: 'u2',
      role: 'user',
      content: [{ type: 'text', text: 'ECHO_PROMPT Turn 2 check' }],
      source: { kind: 'user' },
    };
    const t2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-compact-1',
        messages: [devV1, u1, a1, devTailUpdate, u2],
        tools,
      }),
    );
    const t2Text = t2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    const t2Finish = t2Chunks.find((c) => c.type === 'finish');
    assert.equal(t2Finish.replayState.response.acpSessionId, sess1);
    assert.match(t2Text, new RegExp(`Session=${sess1} Turn=2`));
    assert.match(t2Text, /CTX_OS_STATE_V2_APPENDED/);
    assert.doesNotMatch(t2Text, /<conversation_history>/);

    const a2 = {
      id: 'a2',
      role: 'assistant',
      content: [{ type: 'text', text: t2Text }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t2Finish.replayState },
    };

    // Turn 3: Compaction or in-place replacement before a2 resets to a fresh ACP session (Turn=1)
    const devV2 = {
      id: 'dev-ctx',
      role: 'developer',
      content: [{ type: 'text', text: 'CTX_OS_STATE_V2_REPLACED' }],
      source: { kind: 'developer' },
    };
    const summaryMsg = {
      id: 'sum-1',
      role: 'user',
      content: [{ type: 'text', text: 'COMPACTED_SUMMARY_MARKER' }],
      source: { kind: 'user' },
    };
    const u3 = {
      id: 'u3',
      role: 'user',
      content: [{ type: 'text', text: 'ECHO_PROMPT Turn 3 after compaction' }],
      source: { kind: 'user' },
    };
    const t3Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-compact-1',
        messages: [devV2, summaryMsg, devTailUpdate, u2, a2, u3],
        tools,
      }),
    );
    const t3Text = t3Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    const t3Finish = t3Chunks.find((c) => c.type === 'finish');
    const sess2 = t3Finish.replayState.response.acpSessionId;
    assert.notEqual(sess2, sess1, 'Prefix compaction must force a fresh ACP session');
    assert.match(t3Text, new RegExp(`Session=${sess2} Turn=2`));
    assert.doesNotMatch(t3Text, /<conversation_history>/);
    assert.match(t3Text, /COMPACTED_SUMMARY_MARKER/);
    assert.doesNotMatch(t3Text, /DROPPED_SECRET_TURN_1/);

    const a3 = {
      id: 'a3',
      role: 'assistant',
      content: [{ type: 'text', text: t3Text }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t3Finish.replayState },
    };

    // Turn 4: subsequent turn resumes normal warm incremental reuse on sess2 (Turn=2)
    const u4 = {
      id: 'u4',
      role: 'user',
      content: [{ type: 'text', text: 'CALL_PARALLEL_TOOLS trigger mid-turn' }],
      source: { kind: 'user' },
    };
    const t4ToolChunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-compact-1',
        messages: [devV2, summaryMsg, devTailUpdate, u2, a2, u3, a3, u4],
        tools,
      }),
    );
    const t4ToolFinish = t4ToolChunks.find((c) => c.type === 'finish');
    assert.equal(t4ToolFinish?.reason.kind, 'tool-calls');
    assert.equal(t4ToolFinish.replayState.response.acpSessionId, sess2, 'Turn 4 starts warm on sess2');
    const toolBlocks = t4ToolChunks
      .filter((c) => c.type === 'block-end' && c.block.type === 'tool-call')
      .map((c) => c.block);
    assert.equal(toolBlocks.length, 2);

    const a4Tools = {
      id: 'a4-tools',
      role: 'assistant',
      content: toolBlocks,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t4ToolFinish.replayState },
    };
    const tr1 = {
      id: 'tr-1',
      role: 'tool',
      toolCallId: toolBlocks[0].id,
      content: [{ type: 'text', text: 'ECHO_PROMPT LEFT_OUT' }],
      source: { kind: 'tool' },
    };
    const tr2 = {
      id: 'tr-2',
      role: 'tool',
      toolCallId: toolBlocks[1].id,
      content: [{ type: 'text', text: 'RIGHT_OUT' }],
      source: { kind: 'tool' },
    };

    // Mid-turn compaction replaces [summaryMsg, u2, a2, u3, a3] before a4Tools while pending MCP calls are open
    const midTurnSummary = {
      id: 'sum-mid',
      role: 'user',
      content: [{ type: 'text', text: 'MID_TURN_COMPACTED_SUMMARY' }],
      source: { kind: 'user' },
    };
    const t4AfterMidCompact = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-compact-1',
        messages: [devV2, midTurnSummary, u4, a4Tools, tr1, tr2],
        tools,
      }),
    );
    const t4FinalText = t4AfterMidCompact.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    const t4FinalFinish = t4AfterMidCompact.find((c) => c.type === 'finish');
    const sess3 = t4FinalFinish.replayState.response.acpSessionId;
    assert.notEqual(sess3, sess2, 'Mid-turn compaction must abort stale ACP session and open a fresh one');
    assert.match(t4FinalText, new RegExp(`Session=${sess3} Turn=2`));
    assert.doesNotMatch(t4FinalText, /<conversation_history>/);
    assert.match(t4FinalText, /MID_TURN_COMPACTED_SUMMARY/);
    assert.match(t4FinalText, /LEFT_OUT/);
    assert.match(t4FinalText, /RIGHT_OUT/);
    assert.doesNotMatch(t4FinalText, /COMPACTED_SUMMARY_MARKER/);

    // Verify resume-incremental across worker restart: intact prefix resumes sess3 via session/load,
    // whereas compacted prefix before anchor forces a fresh ACP session instead of resuming stale context.
    const a4Final = {
      id: 'a4-final',
      role: 'assistant',
      content: [{ type: 'text', text: t4FinalText }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t4FinalFinish.replayState },
    };
    const u5 = {
      id: 'u5',
      role: 'user',
      content: [{ type: 'text', text: 'ECHO_PROMPT Turn 5 after restart' }],
      source: { kind: 'user' },
    };

    const resumedAdapter = new AgyAcpAdapter({
      getConfig: () => resolveAgyAcpConfig({ ...cfg, resumeSessions: true }),
    });
    try {
      await resumedAdapter.listModels('agy-acp');

      // Intact history -> resumes sess3 via session/load (Turn=2, no <conversation_history>)
      const intactResumeChunks = await collectChunks(
        resumedAdapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-compact-1',
          messages: [devV2, midTurnSummary, u4, a4Tools, tr1, tr2, a4Final, u5],
          tools,
        }),
      );
      const intactResumeText = intactResumeChunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
      const intactResumeFinish = intactResumeChunks.find((c) => c.type === 'finish');
      assert.equal(intactResumeFinish.replayState.response.acpSessionId, sess3);
      assert.match(intactResumeText, new RegExp(`Session=${sess3} Turn=2`));
      assert.doesNotMatch(intactResumeText, /<conversation_history>/);

      // Simulate restart again, now with compacted prefix before a4Final -> refuses session/load, opens fresh session
      await resumedAdapter.dispose();
      const postRestartSummary = {
        id: 'sum-restart',
        role: 'user',
        content: [{ type: 'text', text: 'POST_RESTART_COMPACTED_SUMMARY' }],
        source: { kind: 'user' },
      };
      const compactedResumeChunks = await collectChunks(
        resumedAdapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-compact-1',
          messages: [devV2, postRestartSummary, a4Final, u5],
          tools,
        }),
      );
      const compactedResumeText = compactedResumeChunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
      const compactedResumeFinish = compactedResumeChunks.find((c) => c.type === 'finish');
      const sessAfterCompactedResume = compactedResumeFinish.replayState.response.acpSessionId;
      assert.notEqual(sessAfterCompactedResume, sess3, 'Compacted history must not resume stale ACP session');
      assert.match(compactedResumeText, new RegExp(`Session=${sessAfterCompactedResume} Turn=2`));
      assert.doesNotMatch(compactedResumeText, /<conversation_history>/);
      assert.match(compactedResumeText, /POST_RESTART_COMPACTED_SUMMARY/);
    } finally {
      await resumedAdapter.dispose();
    }
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('AgyAcpAdapter reports each step of a 6-step tool loop as its own usage: occupancy stays ~18% and the chunks sum to agy\'s running total', async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-usage-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    poolSize: 1,
    batchWindowMs: 10,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const messages = [
      {
        id: 'u-loop',
        role: 'user',
        content: [{ type: 'text', text: 'Run CALL_SIX_STEP_LOOP' }],
        source: { kind: 'user' },
      },
    ];

    const stepUsages = [];
    let finishKind = 'tool-calls';
    let step = 0;

    while (finishKind === 'tool-calls' && step++ < 10) {
      const chunks = await collectChunks(
        adapter.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-usage-loop',
          messages,
          tools,
        }),
      );
      const usageChunk = chunks.find((c) => c.type === 'usage');
      assert.ok(usageChunk, `Expected usage chunk on step ${step}`);
      stepUsages.push(usageChunk.usage);

      const finish = chunks.find((c) => c.type === 'finish');
      finishKind = finish.reason.kind;
      const blocks = chunks.filter((c) => c.type === 'block-end').map((c) => c.block);
      messages.push({
        id: `a-loop-${step}`,
        role: 'assistant',
        content: blocks,
        source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: finish.replayState },
      });
      if (finishKind === 'tool-calls') {
        for (const tc of blocks.filter((b) => b.type === 'tool-call')) {
          messages.push({
            id: `t-loop-${step}`,
            role: 'tool',
            toolCallId: tc.id,
            content: [{ type: 'text', text: `ok-${step}` }],
            source: { kind: 'tool' },
          });
        }
      }
    }

    assert.equal(finishKind, 'stop');
    assert.equal(stepUsages.length, 6);
    // Each chunk is the model call that just ended: 2,000 input + 178,000 cached read = 18% of the
    // 1M window, never the running total (which crosses 100% at step 6).
    for (const [i, u] of stepUsages.entries()) {
      assert.equal(u.inputTokens, 2_000, `step ${i + 1} input`);
      assert.equal(u.cacheReadTokens, 178_000, `step ${i + 1} cached read`);
      assert.equal(u.outputTokens, 600, `step ${i + 1} output`);
      assert.equal(u.reasoningTokens, 200, `step ${i + 1} thought`);
      assert.equal(u.totalTokens, 180_600, `step ${i + 1} total`);
    }
    // Conservation: the chunks sum to the final running total agy reports in PromptResponse.usage,
    // and the final response adds nothing on top.
    const sum = (key) => stepUsages.reduce((acc, u) => acc + (u[key] ?? 0), 0);
    assert.equal(sum('totalTokens'), 6 * 180_600);
    assert.equal(sum('inputTokens') + sum('cacheReadTokens'), 12_000 + 1_068_000);
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('AgyAcpAdapter reports nothing between steps when agy omits turnUsage, only the final PromptResponse.usage once, and compacts on a one-shot session', async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-sparse-resume-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    resumeSessions: true,
  });
  const tools = [
    { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
  ];

  const adapter1 = new AgyAcpAdapter({ getConfig: () => cfg });
  const history = [
    {
      id: 'u-res-1',
      role: 'user',
      content: [{ type: 'text', text: 'Warm baseline turn 1' }],
      source: { kind: 'user' },
    },
  ];

  try {
    // Turn 1 is a plain single-step turn: one usage chunk equal to PromptResponse.usage.
    const t1Chunks = await collectChunks(
      adapter1.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-resume-baseline',
        messages: history,
        tools,
      }),
    );
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    const t1Usages = t1Chunks.filter((c) => c.type === 'usage');
    assert.equal(t1Usages.length, 1);
    assert.equal(t1Usages[0].usage.totalTokens, 1450);
    assert.equal(t1Finish.replayState.response.cachedPromptBaseline, undefined, 'no cache baseline is persisted any more');
    const t1Blocks = t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block);
    history.push({
      id: 'a-res-1',
      role: 'assistant',
      content: t1Blocks,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    });
  } finally {
    await adapter1.dispose();
  }

  // Restart adapter -> Turn 2 resumes via session/load and runs a 4-step loop with ZERO turnUsage frames
  const adapter2 = new AgyAcpAdapter({ getConfig: () => cfg });
  try {
    history.push({
      id: 'u-res-2',
      role: 'user',
      content: [{ type: 'text', text: 'Run CALL_SPARSE_USAGE_LOOP after restart' }],
      source: { kind: 'user' },
    });

    const stepUsages = [];
    let finishKind = 'tool-calls';
    let step = 0;
    while (finishKind === 'tool-calls' && step++ < 10) {
      const chunks = await collectChunks(
        adapter2.stream({
          provider: 'agy-acp',
          model: 'gemini-4-carbon',
          sessionId: 'dsh-resume-baseline',
          messages: history,
          tools,
        }),
      );
      const finish = chunks.find((c) => c.type === 'finish');
      finishKind = finish.reason.kind;
      const stepUsageChunks = chunks.filter((c) => c.type === 'usage');
      if (finishKind === 'tool-calls') {
        // No authoritative data for the intermediate steps: no usage chunk is invented for them.
        assert.equal(stepUsageChunks.length, 0, `sparse step ${step} must not report estimated usage`);
      } else {
        stepUsages.push(...stepUsageChunks.map((c) => c.usage));
      }
      const blocks = chunks.filter((c) => c.type === 'block-end').map((c) => c.block);
      history.push({
        id: `a-res-2-${step}`,
        role: 'assistant',
        content: blocks,
        source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: finish.replayState },
      });
      if (finishKind === 'tool-calls') {
        for (const tc of blocks.filter((b) => b.type === 'tool-call')) {
          history.push({
            id: `t-res-2-${step}`,
            role: 'tool',
            toolCallId: tc.id,
            content: [{ type: 'text', text: `res-${step}` }],
            source: { kind: 'tool' },
          });
        }
      }
    }

    assert.equal(finishKind, 'stop');
    // The final PromptResponse.usage is reported exactly once, as a whole, when it arrives.
    assert.equal(stepUsages.length, 1);
    assert.equal(stepUsages[0].totalTokens, 25_150);
    assert.equal(stepUsages.reduce((s, u) => s + u.inputTokens, 0), 8_200);
    assert.equal(stepUsages.reduce((s, u) => s + (u.cacheReadTokens ?? 0), 0), 16_500);
    assert.equal(stepUsages.reduce((s, u) => s + u.outputTokens, 0), 450);

    // Compaction (`purpose: 'compaction'`) runs on its own one-shot ACP session with DSH's messages
    // executed verbatim: the selected history goes into the fresh session's SQLite trajectory and
    // only the compaction directive is prompted. The main-line session is never touched, and the
    // one-shot session's files are gone once it is closed.
    const warmSessionBeforeCompact = history[history.length - 1].source.replayState.response.acpSessionId;
    // Select only Turn 1 (`history.slice(0, 2)`) while Turn 2 (`CALL_SPARSE_USAGE_LOOP`) is retained.
    const compactionMessages = [
      ...history.slice(0, 2),
      {
        role: 'user',
        content: [{ type: 'text', text: 'ECHO_PROMPT You are now acting as a compaction engine. Output only checkpoint text.' }],
      },
    ];

    const compactChunks = await collectChunks(
      adapter2.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-resume-baseline',
        purpose: 'compaction',
        messages: compactionMessages,
        tools,
      }),
    );
    const compactFinish = compactChunks.find((c) => c.type === 'finish');
    assert.equal(compactFinish.reason.kind, 'stop');
    const compactSessionId = compactFinish.replayState.response.acpSessionId;
    assert.notEqual(compactSessionId, warmSessionBeforeCompact, 'compaction never runs on the main-line ACP session');
    const compactText = compactChunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(compactText, new RegExp(`Session=${compactSessionId} `));
    assert.match(compactText, /Prompt="ECHO_PROMPT You are now acting as a compaction engine\. Output only checkpoint text\."/);
    assert.match(compactText, /DbText="[\s\S]*Warm baseline turn 1/, 'DSH history reaches the one-shot session through SQLite hydration');
    assert.deepEqual(sessionFiles(compactSessionId), [], 'the one-shot session is removed from disk once closed');

    // Next post-compaction assistant turn starts cleanly on a fresh ACP session with the compacted checkpoint
    const postCompactChunks = await collectChunks(
      adapter2.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-resume-baseline',
        messages: [
          {
            id: 'ckpt-1',
            role: 'user',
            content: [{ type: 'text', text: '<compacted-summary>Condensed Turn 1</compacted-summary>' }],
            source: { kind: 'user' },
          },
          ...history.slice(2),
          {
            id: 'u-res-3',
            role: 'user',
            content: [{ type: 'text', text: 'Continue after compaction' }],
            source: { kind: 'user' },
          },
        ],
        tools,
      }),
    );
    const postCompactFinish = postCompactChunks.find((c) => c.type === 'finish');
    assert.notEqual(
      postCompactFinish.replayState.response.acpSessionId,
      warmSessionBeforeCompact,
      'Post-compaction conversation must open a clean ACP session without compaction prompt residue',
    );
  } finally {
    await adapter2.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

const user = text => ({ role: 'user', content: [{ type: 'text', text }] });
function assistant(chunks) {
  return {
    id: 'reply', role: 'assistant',
    content: chunks.filter(c => c.type === 'block-end').map(c => c.block),
    source: { replayState: chunks.find(c => c.type === 'finish').replayState },
  };
}

test('issue #5: fresh, warm and resumed requests use only advertised IDs', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-model-'));
  const cfg = resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, workingDirectory: dir });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });
  t.after(async () => {
    await adapter.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  const log = () => fs.readFileSync(path.join(dir, 'rpc.log'), 'utf8');
  const models = path.join(dir, 'catalog.json');
  const turn = (messages, model = 'gemini-4-carbon') => collectChunks(adapter.stream({
    provider: 'agy-acp', sessionId: 'cold', model, reasoningEffort: 'medium', messages,
  }));
  fs.writeFileSync(models, JSON.stringify([{ modelId: 'gemini-4-carbon', name: 'Carbon' }]));
  const start = user('hello');
  const reply = assistant(await turn([start]));
  assert.equal(log().match(/session\/new/g)?.length, 1);
  assert.match(log(), /session\/set_model:gemini-4-carbon\n/);
  const history = [start, reply, user('continue')];
  const second = assistant(await turn(history));
  assert.equal(log().match(/session\/set_model/g)?.length, 1);
  assert.equal(log().match(/session\/new/g)?.length, 1);
  await adapter.dispose();
  adapter.catalog.update([]);
  const resumed = [...history, second, user('resume')];
  await turn(resumed);
  assert.match(log(), /session\/resume:[\s\S]*session\/new:[\s\S]*session\/set_model:gemini-4-carbon\n/);
  assert.doesNotMatch(log(), /session\/load/, 'a resume-capable host never replays history through session/load');
  assert.doesNotMatch(log(), /carbon-medium/);
  fs.writeFileSync(models, '[]');
  for (const cached of [true, false]) {
    if (!cached) adapter.catalog.update([]);
    const prior = log();
    await assert.rejects(turn([user('restart')]), /empty model catalog/);
    const calls = log().slice(prior.length);
    assert.equal(calls.match(/session\/new/g)?.length, 1);
    assert.doesNotMatch(calls, /session\/(set_model|prompt)/);
  }
});

test('issue #5: direct slot rejects unavailable warm switch before sending RPCs', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-slot-'));
  const cfg = resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, workingDirectory: dir });
  const catalog = new AgyModelCatalog({ cacheDir: dir });
  const mcpBridge = new LoopbackMcpBridge();
  const slot = new SessionRuntime({ id: 'direct', getConfig: () => cfg, catalog, mcpBridge });
  t.after(async () => {
    await slot.dispose();
    await mcpBridge.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  fs.writeFileSync(path.join(dir, 'catalog.json'), JSON.stringify([{ modelId: 'gemini-4-carbon', name: 'Carbon' }]));
  const log = () => fs.readFileSync(path.join(dir, 'rpc.log'), 'utf8');
  const turn = (messages, model) => collectChunks(slot.streamTurn({
    provider: 'agy-acp', sessionId: 'direct', model, reasoningEffort: 'medium', messages,
  }));
  const first = user('hello');
  const reply = assistant(await turn([first], 'gemini-4-carbon'));
  const prior = log();
  assert.equal(prior.match(/session\/new/g)?.length, 1);
  assert.match(prior, /session\/set_model:gemini-4-carbon\n/);
  await assert.rejects(turn([first, reply, user('switch')], 'unlisted'), /not available/);
  assert.doesNotMatch(log().slice(prior.length), /session\/(new|load|set_model|prompt)/);
});

function muxFixture(t, idleTtlMs = 0) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-mux-'));
  const cfg = { ...resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, workingDirectory: dir }), idleTtlMs };
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });
  t.after(async () => {
    await adapter.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  return (sessionId, messages, tools = []) => collectChunks(adapter.stream({
    provider: 'agy-acp', model: 'gemini-4-carbon', sessionId, messages, tools,
  }));
}

test('eight interleaved sessions share one ACP child and isolate permissions, MCP routes, streams and results', { timeout: 12000 }, async t => {
  const turn = muxFixture(t);
  const members = Array.from({ length: 8 }, (_, i) => ({
    session: 'team-' + i,
    tools: ['run_code', 'member_' + i].map(name => ({ name, description: name, parameters: { type: 'object' } })),
    messages: [user('CALL_PTC_MEMBER_' + i)],
  }));
  const calls = await Promise.all(members.map(async m => assistant(await turn(m.session, m.messages, m.tools))));
  const routes = new Set(), pids = new Set(), sessions = new Set();
  await Promise.all(members.map(async (m, i) => {
    const reply = calls[i];
    sessions.add(reply.source.replayState.response.acpSessionId);
    const [call] = reply.content.filter(b => b.type === 'tool-call');
    assert.equal(call.name, 'run_code');
    const args = JSON.parse(call.arguments);
    assert.equal(args.member, String(i));
    assert.equal(args.own, 'allow_once');
    assert.equal(args.foreign, 'reject_once');
    assert.equal(args.unknown, 'reject_once');
    routes.add(args.route);
    pids.add(args.pid);
    const result = { role: 'tool', toolCallId: call.id, content: [{ type: 'text', text: 'reply-' + i }] };
    const final = assistant(await turn(m.session, [...m.messages, reply, result], m.tools));
    assert.deepEqual(final.content, [{ type: 'text', text: `member=${i} result=reply-${i} active=8` }]);
    assert.equal(final.source.replayState.response.acpSessionId, reply.source.replayState.response.acpSessionId);
  }));
  assert.equal(routes.size, 8);
  assert.equal(sessions.size, 8);
  assert.equal(pids.size, 1);
});

test('idle close releases just the idle session while a sibling MCP call waits for DSH', { timeout: 8000 }, async t => {
  const turn = muxFixture(t, 200);
  const tools = ['run_code', 'member_0'].map(name => ({ name, description: name, parameters: { type: 'object' } }));
  const start = user('CALL_PTC_MEMBER_0');
  const reply = assistant(await turn('waiting', [start], tools));
  await turn('idle', [user('hello')]);
  await new Promise(resolve => setTimeout(resolve, 240));
  const call = reply.content.find(b => b.type === 'tool-call');
  const final = assistant(await turn('waiting', [start, reply, {
    role: 'tool', toolCallId: call.id, content: [{ type: 'text', text: 'survived' }],
  }], tools));
  assert.equal(final.content[0].text, 'member=0 result=survived active=1');
});

test('process loss restores saved sessions, cold-replays unavailable sessions, and isolates forks', { timeout: 9000 }, async t => {
  const turn = muxFixture(t);
  const first = user('SAVE_FOR_LOAD');
  const saved = assistant(await turn('saved', [first]));
  const other = assistant(await turn('other', [user('hello')]));
  await assert.rejects(turn('crash', [user('EXIT_FIXTURE_PROCESS')]), /exited unexpectedly/);
  const [resumed, rebuilt, fork] = await Promise.all([
    turn('saved', [first, saved, user('continue')]),
    turn('other', [user('hello'), other, user('member report A'), user('member report B'), user('INSPECT_CURRENT_INPUT')]),
    turn('fork', [first, saved, user('forked')]),
  ].map(p => p.then(assistant)));
  const id = msg => msg.source.replayState.response.acpSessionId;
  assert.equal(id(resumed), id(saved));
  assert.notEqual(id(rebuilt), id(other));
  assert.match(rebuilt.content.at(-1).text, /member report A[\s\S]*member report B/);
  assert.doesNotMatch(rebuilt.content.at(-1).text, /hello/);
  assert.notEqual(id(fork), id(saved));
  assert.match(resumed.content.at(-1).text, /Turn=2/);
  assert.ok(resumed.content.every(b => !b.text.includes('historical load event')));
});

test('straggler parallel tools across batchWindowMs, multimodal tool images, mid-turn job notices, and hot model switch preserve warm session', { timeout: 10000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-straggler-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 20,
  });
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    loadImage: async (ref) => ({
      base64: Buffer.from(`TOOL_IMG:${ref.attachmentId}`).toString('base64'),
      mimeType: ref.mediaType ?? 'image/png',
    }),
  });

  try {
    const resolved = await adapter.resolveModel('agy-acp', 'gemini-4-carbon');
    assert.equal(resolved.systemPromptUpdate, 'in-history');

    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
      { name: 'get_right', description: 'Right', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const sysCarbon = {
      id: 'sys-0',
      role: 'system',
      content: [{ type: 'text', text: 'You are an AI agent powered by DeepSeek Harness.\n\nYou are a coding agent powered by the gemini-4-carbon model.\n\nKeep answers concise.' }],
      source: { kind: 'system-prompt' },
    };
    const u1 = {
      id: 'u-strag-1',
      role: 'user',
      content: [{ type: 'text', text: 'Run CALL_STRAGGLER_TOOLS now' }],
      source: { kind: 'user' },
    };

    // Step 1: Call 1 arrives at 0ms -> flushed after 20ms; Call 2 arrives at 55ms while DSH executes Call 1!
    const s1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-straggler-1',
        messages: [sysCarbon, u1],
        tools,
      }),
    );
    const s1Finish = s1Chunks.find((c) => c.type === 'finish');
    assert.equal(s1Finish.reason.kind, 'tool-calls');
    const warmSessionId = s1Finish.replayState.response.acpSessionId;
    const s1Calls = s1Chunks.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block);
    assert.equal(s1Calls.length, 1);
    assert.equal(s1Calls[0].name, 'get_left');

    // Wait 70ms so Call 2 (sent at 55ms) has arrived at MCP bridge AND its timer elapsed while DSH was busy
    await new Promise((r) => setTimeout(r, 70));

    const a1 = {
      id: 'a-strag-1',
      role: 'assistant',
      content: s1Calls,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s1Finish.replayState },
    };
    const tr1 = {
      id: 'tr-strag-1',
      role: 'tool',
      toolCallId: s1Calls[0].id,
      content: [{ type: 'text', text: 'FIRST_OK' }],
      source: { kind: 'tool' },
    };

    // Step 2: Resolve Call 1 warmly (must NOT cold-replay!) and receive buffered Call 2
    const s2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-straggler-1',
        messages: [sysCarbon, u1, a1, tr1],
        tools,
      }),
    );
    const s2Finish = s2Chunks.find((c) => c.type === 'finish');
    assert.equal(s2Finish.reason.kind, 'tool-calls');
    assert.equal(s2Finish.replayState.response.acpSessionId, warmSessionId, 'Straggler batch must preserve warm session');
    const s2Calls = s2Chunks.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call').map((c) => c.block);
    assert.equal(s2Calls.length, 1);
    assert.equal(s2Calls[0].name, 'get_right');

    // Step 3: Resolve Call 2 with a multimodal tool image + a mid-turn `tool-jobs` completion notice!
    const a2 = {
      id: 'a-strag-2',
      role: 'assistant',
      content: s2Calls,
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s2Finish.replayState },
    };
    const tr2 = {
      id: 'tr-strag-2',
      role: 'tool',
      toolCallId: s2Calls[0].id,
      content: [
        { type: 'text', text: 'SCREENSHOT_CAPTURED' },
        {
          type: 'image',
          attachment: { attachmentId: 'shot-1', mediaType: 'image/png', bytes: 64, width: 20, height: 20 },
        },
      ],
      source: { kind: 'tool' },
    };
    const midTurnJobNotice = {
      id: 'job-notice-1',
      role: 'user',
      content: [{ type: 'text', text: 'background job j1 (bash: build) finished [status: exited(0)]. Output: BUILD_GREEN' }],
      source: { kind: 'tool-jobs', form: 'notice' },
    };

    const s3Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-straggler-1',
        messages: [sysCarbon, u1, a1, tr1, a2, tr2, midTurnJobNotice],
        tools,
      }),
    );
    const s3Text = s3Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    const s3Finish = s3Chunks.find((c) => c.type === 'finish');
    assert.equal(s3Finish.replayState.response.acpSessionId, warmSessionId);
    assert.match(s3Text, new RegExp(`^Straggler=${warmSessionId}:T1:FIRST_OK\\+SCREENSHOT_CAPTURED\\|BLOCK\\|\\[mcp-img:image/png:\\d+\\]\\|BLOCK\\|<dsh_context_note>`));
    assert.match(s3Text, /BUILD_GREEN/);

    // Turn 2: User switches model to Hydrogen -> DSH either appends or replaces persona header with new model name; warm session stays intact (Turn=2)!
    const a3 = {
      id: 'a-strag-3',
      role: 'assistant',
      content: [{ type: 'text', text: s3Text }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: s3Finish.replayState },
    };
    const sysHydrogenReplaced = {
      ...sysCarbon,
      content: [{ type: 'text', text: 'You are an AI agent powered by DeepSeek Harness.\n\nYou are a coding agent powered by the gemini-4-hydrogen model.\n\nKeep answers concise.' }],
    };
    const idleJobWakeup = {
      id: 'job-wakeup-2',
      role: 'user',
      content: [{ type: 'text', text: 'ECHO_PROMPT background job j2 finished [status: exited(0)].' }],
      source: { kind: 'tool-jobs', form: 'notice' },
    };
    const timeSnapshot = {
      id: 'time-2',
      role: 'user',
      content: [{ type: 'text', text: 'Clock reading: 2026-11-26T12:40:00+08:00' }],
      source: { kind: 'time-context', form: 'snapshot' },
    };

    const t2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-hydrogen',
        reasoningEffort: 'xhigh',
        sessionId: 'dsh-straggler-1',
        messages: [sysHydrogenReplaced, u1, a1, tr1, a2, tr2, midTurnJobNotice, a3, idleJobWakeup, timeSnapshot],
        tools,
      }),
    );
    const t2Text = t2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(t2Text, new RegExp(`Session=${warmSessionId} Turn=2 Model=gemini-4-hydrogen-xhigh`));
    // Clock snapshot ordered before job wakeup via `source.kind` even with non-standard English wording!
    assert.ok(t2Text.indexOf('Clock reading:') < t2Text.indexOf('background job j2 finished'));
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

test('AgyAcpAdapter converts 300KB non-Gemini conversation into native SQLite trajectory and reloads MCP tools in-place on ToolSearch activation', { timeout: 10000 }, async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-db-sync-'));
  const prevStateDir = process.env.AGY_STATE_DIR;
  process.env.AGY_STATE_DIR = tmpRoot;

  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    workingDirectory: tmpRoot,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });

  try {
    // 1. Simulate a 300KB multi-turn DeepSeek/Claude conversation switching mid-session to agy-acp
    const bigToolDump = 'LOG_LINE_0123456789ABCDEF\n'.repeat(12_500); // ~325 KB (> 192 KB agy prompt cap!)
    const toolsInitial = [
      { name: 'tool_search', description: 'Search tools', parameters: { type: 'object' } },
      { name: 'read', description: 'Read file', parameters: { type: 'object' } },
      { name: 'activated_later', description: 'Deferred', parameters: { type: 'object' }, deferLoading: true },
    ];

    const historyFromClaude = [
      { id: 'u-c1', role: 'user', content: [{ type: 'text', text: 'Inspect big build log' }], source: { kind: 'user' } },
      {
        id: 'a-c1',
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'Claude thinking...' },
          { type: 'text', text: 'Reading log now.' },
          { type: 'tool-call', id: 'toolu_claude_1', name: 'read', arguments: '{"file_path":"build.log"}' },
        ],
        source: { provider: 'anthropic', model: 'claude-sonnet-4-5' },
      },
      {
        id: 't-c1',
        role: 'tool',
        toolCallId: 'toolu_claude_1',
        content: [{ type: 'text', text: bigToolDump }],
        source: { kind: 'tool' },
      },
      {
        id: 'a-c2',
        role: 'assistant',
        content: [{ type: 'text', text: 'Build log analyzed on Claude.' }],
        source: { provider: 'anthropic', model: 'claude-sonnet-4-5' },
      },
      {
        id: 'u-now',
        role: 'user',
        content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY Switched to Gemini — keep going!' }],
        source: { kind: 'user' },
      },
    ];

    const turn1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-cross-model-1',
        messages: historyFromClaude,
        tools: toolsInitial,
      }),
    );
    const turn1Finish = turn1Chunks.find((c) => c.type === 'finish');
    const turn1Text = turn1Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    const report1 = JSON.parse(turn1Text);

    // Verify 325KB history went into SQLite steps (14,15,15,132,15), NOT into session/prompt!
    assert.equal(report1.dbStepTypes, '14,15,15,132,15');
    assert.equal(report1.hasHistoryTagInPrompt, false);
    assert.ok(report1.promptBytes < 2000, `Expected tiny incremental prompt, got ${report1.promptBytes} bytes`);
    assert.equal(report1.mcpTools, 'tool_search,read', 'deferLoading tool must not be eagerly mounted');
    assert.match(report1.promptText, /Switched to Gemini — keep going!/);

    // 2. Next turn: DSH upper-layer ToolSearch activates `activated_later` (deferLoading removed) ->
    //    must reload MCP catalog via session/load on the EXACT SAME acpSessionId!
    const aGem1 = {
      id: 'a-gem-1',
      role: 'assistant',
      content: [{ type: 'text', text: turn1Text }],
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: turn1Finish.replayState },
    };
    const toolsAfterSearch = toolsInitial.map(({ deferLoading: _d, ...rest }) => rest);

    const turn2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-cross-model-1',
        messages: [
          ...historyFromClaude,
          aGem1,
          { id: 'u-next', role: 'user', content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY Check newly activated tool' }], source: { kind: 'user' } },
        ],
        tools: toolsAfterSearch,
      }),
    );
    const turn2Finish = turn2Chunks.find((c) => c.type === 'finish');
    const report2 = JSON.parse(
      turn2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text,
    );

    assert.equal(
      turn2Finish.replayState.response.acpSessionId,
      turn1Finish.replayState.response.acpSessionId,
      'Activating a ToolSearch tool must preserve the exact same ACP session via session/load',
    );
    assert.equal(report2.mcpTools, 'tool_search,read,activated_later');
    assert.equal(report2.dbStepCount, 5);
  } finally {
    if (prevStateDir === undefined) delete process.env.AGY_STATE_DIR;
    else process.env.AGY_STATE_DIR = prevStateDir;
    await adapter.dispose();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('AgyAcpAdapter runs mid-turn compaction on its own one-shot ACP session and leaves the suspended main turn untouched', async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-midturn-compact-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 25,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });
  const toolResultMessage = (toolCallId, text, id) => ({
    id, role: 'tool', toolCallId, content: [{ type: 'text', text }], source: { kind: 'tool' },
  });

  const tools = [
    { name: 'get_left', description: 'Get left value', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    { name: 'get_right', description: 'Get right value', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
  ];

  try {
    // Turn 1: establish a warm ACP session
    const u1 = { id: 'u-mt-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Turn 1 baseline' }], source: { kind: 'user' } };
    const t1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-midturn-compact-1',
        messages: [u1],
        tools,
      }),
    );
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    assert.equal(t1Finish.reason.kind, 'stop');
    const warmSessionId = t1Finish.replayState.response.acpSessionId;
    const a1 = {
      id: 'a-mt-1',
      role: 'assistant',
      content: t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    };

    // Turn 2 Step 1: trigger parallel tool calls so the ACP session suspends with pendingToolCallIds > 0
    const u2 = { id: 'u-mt-2', role: 'user', content: [{ type: 'text', text: 'CALL_PARALLEL_TOOLS inspect files' }], source: { kind: 'user' } };
    const t2Step1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-midturn-compact-1',
        messages: [u1, a1, u2],
        tools,
      }),
    );
    const t2Step1Finish = t2Step1Chunks.find((c) => c.type === 'finish');
    assert.equal(t2Step1Finish.reason.kind, 'tool-calls');
    assert.equal(t2Step1Finish.replayState.response.acpSessionId, warmSessionId);

    // Mid-turn compaction triggers BEFORE DSH resolves the pending tool calls. It runs on its own
    // one-shot session: history → fresh SQLite trajectory, only the directive prompted, files
    // deleted afterwards. The suspended main turn is not cancelled or closed.
    const compactChunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-midturn-compact-1',
        purpose: 'compaction',
        messages: [
          u1,
          a1,
          {
            role: 'user',
            content: [{ type: 'text', text: 'ECHO_PROMPT Summarize earlier span into checkpoint.' }],
          },
        ],
        tools,
      }),
    );
    const compactFinish = compactChunks.find((c) => c.type === 'finish');
    assert.equal(compactFinish.reason.kind, 'stop');
    const compactSessionId = compactFinish.replayState.response.acpSessionId;
    assert.notEqual(compactSessionId, warmSessionId, 'compaction never runs on the main-line ACP session');
    const compactText = compactChunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(compactText, new RegExp(`Session=${compactSessionId} `));
    assert.match(compactText, /Prompt="ECHO_PROMPT Summarize earlier span into checkpoint\."/);
    assert.doesNotMatch(compactText, /Prompt="[^"]*Turn 1 baseline/);
    assert.match(compactText, /DbText="[\s\S]*Turn 1 baseline/, 'DSH history reaches the one-shot session through SQLite hydration');
    assert.deepEqual(sessionFiles(compactSessionId), [], 'the one-shot session is removed from disk once closed');

    // The suspended main turn is still warm: delivering the tool results continues on the same session.
    const step1Blocks = t2Step1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block);
    const results = step1Blocks
      .filter((b) => b.type === 'tool-call')
      .map((tc, i) => toolResultMessage(tc.id, `res-${i}`, `t-mt-2-${i}`));
    const t2Step2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-midturn-compact-1',
        messages: [
          u1,
          a1,
          u2,
          { id: 'a-mt-2', role: 'assistant', content: step1Blocks, source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t2Step1Finish.replayState } },
          ...results,
        ],
        tools,
      }),
    );
    const t2Step2Finish = t2Step2Chunks.find((c) => c.type === 'finish');
    assert.equal(t2Step2Finish.reason.kind, 'stop');
    assert.equal(t2Step2Finish.replayState.response.acpSessionId, warmSessionId, 'compaction left the suspended main turn intact');
    assert.match(t2Step2Chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text, /Combined=/);

    // Post-compaction main turn (mutated prefix) opens a fresh clean ACP session cleanly.
    const postChunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-midturn-compact-1',
        messages: [
          { id: 'ckpt-mt', role: 'user', content: [{ type: 'text', text: '<compacted-summary>Turn 1</compacted-summary>' }], source: { kind: 'user' } },
          { id: 'u-mt-3', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Resume after mid-turn compaction' }], source: { kind: 'user' } },
        ],
        tools,
      }),
    );
    const postFinish = postChunks.find((c) => c.type === 'finish');
    assert.equal(postFinish.reason.kind, 'stop');
    assert.notEqual(postFinish.replayState.response.acpSessionId, warmSessionId);
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});

const finishChunk = chunks => chunks.find(c => c.type === 'finish');
const textOf = chunks => chunks.find(c => c.type === 'block-end' && c.block.type === 'text').block.text;
const promptCount = dir => fs.readFileSync(path.join(dir, 'rpc.log'), 'utf8').match(/session\/prompt/g)?.length ?? 0;

test('Wave 1: a whitespace-only final reply fails as EMPTY_RESPONSE on the same warm session with no hidden re-prompt', { timeout: 10000 }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-empty-final-'));
  const cfg = resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, batchWindowMs: 10, workingDirectory: dir });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg, cacheDir: dir });
  const tools = [
    { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
  ];
  const stream = (sessionId, messages) => collectChunks(adapter.stream({
    provider: 'agy-acp', model: 'gemini-4-carbon', sessionId, messages, tools,
  }));
  const isEmptyResponse = err => err?.code === 'EMPTY_RESPONSE' && /without any visible text/.test(err.message);

  try {
    fs.writeFileSync(path.join(dir, 'catalog.json'), JSON.stringify([{ modelId: 'gemini-4-carbon', name: 'Carbon' }]));

    // Step 1: a tool call on a fresh session.
    const messages = [{ id: 'u-b1-1', role: 'user', content: [{ type: 'text', text: 'CALL_TOOL_THEN_WHITESPACE_FINAL' }], source: { kind: 'user' } }];
    const step1 = await stream('dsh-empty-final', messages);
    const step1Finish = finishChunk(step1);
    assert.equal(step1Finish.reason.kind, 'tool-calls');
    const sessId = step1Finish.replayState.response.acpSessionId;
    const step1Blocks = step1.filter(c => c.type === 'block-end').map(c => c.block);
    const tc = step1Blocks.find(b => b.type === 'tool-call');
    assert.ok(tc);
    const promptsAfterStep1 = promptCount(dir);

    messages.push(
      { id: 'a-b1-1', role: 'assistant', content: step1Blocks, source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: step1Finish.replayState } },
      { id: 't-b1-1', role: 'tool', toolCallId: tc.id, content: [{ type: 'text', text: 'TOOL_DATA_OK' }], source: { kind: 'tool' } },
    );

    // Step 2 delivers the tool result to the still-running prompt; fake-agy then closes that prompt
    // with a banner + reasoning + "\n" + end_turn. Wave 1 reports the empty step as EMPTY_RESPONSE
    // (DSH's own retry policy decides what happens next) instead of nudging the warm session with a
    // hidden continuation prompt.
    await assert.rejects(stream('dsh-empty-final', messages), isEmptyResponse);
    assert.equal(promptCount(dir), promptsAfterStep1, 'no hidden re-prompt: the tool-result step sends no new session/prompt');

    // The same rule applies to a cold session whose very first reply is whitespace-only.
    const promptsBeforeCold = promptCount(dir);
    await assert.rejects(
      stream('dsh-empty-final-cold', [{ id: 'u-ex-1', role: 'user', content: [{ type: 'text', text: 'ALWAYS_WHITESPACE_FINAL' }], source: { kind: 'user' } }]),
      isEmptyResponse,
    );
    assert.equal(promptCount(dir), promptsBeforeCold + 1);
    const log = fs.readFileSync(path.join(dir, 'rpc.log'), 'utf8');
    assert.equal(log.match(/session\/new/g)?.length, 2, 'one fresh session per DSH session, nothing speculative');
  } finally {
    await adapter.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('Wave 1: a failed session/resume never patches the original trajectory, says why, and cold-rebuilds on a fresh session', { timeout: 12000 }, async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-no-repair-'));
  const prevStateDir = process.env.AGY_STATE_DIR;
  const stateDir = path.join(tmpRoot, 'agy-state');
  process.env.AGY_STATE_DIR = stateDir;
  const logs = [];
  const logger = {
    info: m => logs.push(['info', String(m)]),
    warn: m => logs.push(['warn', String(m)]),
    error: m => logs.push(['error', String(m)]),
  };
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
    workingDirectory: tmpRoot,
    resumeSessions: true,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg, cacheDir: tmpRoot, logger });
  let noDbAdapter;
  const tools = [
    { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
  ];
  const stream = (sessionId, messages, extra = {}) => collectChunks(adapter.stream({
    provider: 'agy-acp', model: 'gemini-4-carbon', sessionId, messages, tools, ...extra,
  }));
  const sha256 = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');

  try {
    fs.writeFileSync(path.join(tmpRoot, 'catalog.json'), JSON.stringify([{ modelId: 'gemini-4-carbon', name: 'Carbon' }]));
    fs.mkdirSync(path.join(stateDir, 'conversations'), { recursive: true });

    // Turn 1 establishes S1 with a complete trajectory.
    const t1 = await stream('dsh-no-repair', [{ id: 'u-t1', role: 'user', content: [{ type: 'text', text: 'hello' }] }]);
    const s1 = finishChunk(t1).replayState.response.acpSessionId;
    const a1 = {
      id: 'a-t1',
      role: 'assistant',
      content: t1.filter(c => c.type === 'block-end').map(c => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: finishChunk(t1).replayState },
    };

    // Turn 2 is aborted mid-flight, leaving a dangling (cancelled) tail in S1's SQLite file.
    const ac = new AbortController();
    setTimeout(() => ac.abort(new Error('User aborted turn 2')), 60);
    await assert.rejects(
      stream('dsh-no-repair', [{ id: 'u-t1', role: 'user', content: [{ type: 'text', text: 'hello' }] }, a1, { id: 'u-t2', role: 'user', content: [{ type: 'text', text: 'WAIT_UNTIL_CANCELLED' }] }], { signal: ac.signal }),
      /User aborted turn 2/,
    );
    const s1Db = path.join(stateDir, 'conversations', `${s1}.db`);
    assert.ok(fs.existsSync(s1Db), 'aborted turn leaves the trajectory on disk');
    const before = sha256(s1Db);

    // Turn 3: agy refuses to resume S1. The adapter must leave the file untouched and rebuild cold.
    fs.writeFileSync(path.join(tmpRoot, 'fail-resume'), '1');
    const logBeforeTurn3 = fs.readFileSync(path.join(tmpRoot, 'rpc.log'), 'utf8');
    const t3 = await stream('dsh-no-repair', [
      { id: 'u-t1', role: 'user', content: [{ type: 'text', text: 'hello' }] },
      a1,
      { id: 'u-t3', role: 'user', content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY after failed resume' }] },
    ]);
    const s3 = finishChunk(t3).replayState.response.acpSessionId;
    assert.notEqual(s3, s1, 'fallback continues on a fresh ACP session');
    assert.equal(sha256(s1Db), before, 'the original trajectory must never be patched in place');
    const warn = logs.find(([level, msg]) => level === 'warn' && msg.includes(s1));
    assert.ok(warn, 'the failed resume is reported through the logger');
    assert.match(warn[1], /could not be resumed \(.*No saved session.*\); falling back to cold rebuild/);
    const report = JSON.parse(textOf(t3));
    assert.equal(report.hasHistoryTagInPrompt, false, 'history is rebuilt through SQLite hydration, never XML');
    assert.match(report.dbStepTypes, /^14,15/);
    assert.match(
      fs.readFileSync(path.join(tmpRoot, 'rpc.log'), 'utf8').slice(logBeforeTurn3.length),
      /^session\/resume:[\s\S]*session\/new:[\s\S]*session\/load:/,
      'resume attempt → fresh session → hydrate + load',
    );

    // Cold rebuild on a multi-turn cross-model history hydrates exclusively from SQLite and stays tiny.
    const hugeDump = 'OLD_WEB_FETCH_PAYLOAD_中文内容_0123456789\n'.repeat(4_000); // ~180KB each
    const postAbortMessages = [
      { id: 'u-13', role: 'user', content: [{ type: 'text', text: 'Turn 13 old question' }] },
      { id: 'a-13', role: 'assistant', source: { provider: 'other', model: 'other' }, content: [{ type: 'tool-call', id: 'agy_call_12', name: 'get_left', arguments: '{"q":"13"}' }] },
      { id: 't-13', role: 'tool', toolCallId: 'agy_call_12', content: [{ type: 'text', text: hugeDump }] },
      { id: 'a-13f', role: 'assistant', source: { provider: 'other', model: 'other' }, content: [{ type: 'text', text: 'Turn 13 answer' }] },
      { id: 'u-17', role: 'user', content: [{ type: 'text', text: 'Turn 17 question' }] },
      { id: 'a-17', role: 'assistant', source: { provider: 'other', model: 'other' }, content: [{ type: 'tool-call', id: 'agy_call_26', name: 'get_left', arguments: '{"q":"17"}' }] },
      { id: 't-17', role: 'tool', toolCallId: 'agy_call_26', content: [{ type: 'text', text: hugeDump }] },
      { id: 'a-17f', role: 'assistant', source: { provider: 'other', model: 'other' }, content: [{ type: 'text', text: '\n' }] },
      { id: 'u-18', role: 'user', content: [{ type: 'text', text: 'Turn 18 why empty reply' }] },
      { id: 'a-18', role: 'assistant', source: { provider: 'other', model: 'other' }, content: [{ type: 'tool-call', id: 'agy_call_32', name: 'get_left', arguments: '{"q":"18"}' }] },
      { id: 't-18', role: 'tool', toolCallId: 'agy_call_32', content: [{ type: 'text', text: 'TURN_18_READ_RESULT' }] },
      { id: 'u-19', role: 'user', content: [{ type: 'text', text: 'INSPECT_DB_TRAJECTORY 你在自己修么？继续对话' }] },
    ];
    const hydrated = await stream('dsh-no-repair-hydrated', postAbortMessages);
    const hydratedReport = JSON.parse(textOf(hydrated));
    assert.equal(hydratedReport.hasHistoryTagInPrompt, false);
    assert.ok(hydratedReport.promptBytes < 2_000, `Hydrated prompt should be tiny, got ${hydratedReport.promptBytes}`);
    assert.ok(
      hydratedReport.dbStepTypes.endsWith(',132,15'),
      `Trailing aborted tool batch must be closed by PLANNER_RESPONSE (15), got ${hydratedReport.dbStepTypes}`,
    );
    assert.match(hydratedReport.promptText, /你在自己修么？继续对话/);

    // Without a SQLite DB file (e.g. broken state dir), multi-turn cold rebuild must fail loudly instead of silently falling back to XML replay!
    delete process.env.AGY_STATE_DIR;
    noDbAdapter = new AgyAcpAdapter({ getConfig: () => cfg, cacheDir: tmpRoot });
    await assert.rejects(
      collectChunks(noDbAdapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        sessionId: 'dsh-no-repair-no-db',
        messages: postAbortMessages,
        tools,
      })),
      /Cannot rebuild multi-turn history/,
    );
  } finally {
    if (prevStateDir === undefined) delete process.env.AGY_STATE_DIR;
    else process.env.AGY_STATE_DIR = prevStateDir;
    await adapter.dispose();
    await noDbAdapter?.dispose();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('purpose="ephemeral" runs on its own one-shot ACP session with the full messages and never touches the main-line session', { timeout: 10000 }, async () => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-ephemeral-test-'));
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 10,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });
  const textBlock = chunks => chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;

  try {
    const tools = [
      { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];
    const mainHistory = [
      { id: 'u-eph-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Main turn 1' }], source: { kind: 'user' } },
    ];

    // Main turn 1 establishes the warm ACP session
    const t1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'high',
        sessionId: 'dsh-ephemeral-1',
        messages: mainHistory,
        tools,
      }),
    );
    const t1Finish = t1Chunks.find((c) => c.type === 'finish');
    assert.equal(t1Finish.reason.kind, 'stop');
    const warmSessionId = t1Finish.replayState.response.acpSessionId;

    mainHistory.push({
      id: 'a-eph-1',
      role: 'assistant',
      content: t1Chunks.filter((c) => c.type === 'block-end').map((c) => c.block),
      source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: t1Finish.replayState },
    });

    // Ephemeral call #1 (e.g. voice draft edit) gets its own one-shot session: DSH's complete
    // messages are executed (history → fresh SQLite trajectory, only the trailing prompt sent),
    // the files are deleted afterwards, and the main-line session is not involved at all.
    const eph1Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'medium',
        sessionId: 'dsh-ephemeral-1',
        purpose: 'ephemeral',
        messages: [
          ...mainHistory,
          { id: 'eph-1', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Ephemeral edit 1' }], source: { kind: 'whisper-voice-edit' } },
        ],
        tools,
      }),
    );
    const eph1Finish = eph1Chunks.find((c) => c.type === 'finish');
    assert.equal(eph1Finish.reason.kind, 'stop');
    const eph1SessionId = eph1Finish.replayState.response.acpSessionId;
    assert.notEqual(eph1SessionId, warmSessionId, 'an ephemeral call never runs on the main-line ACP session');
    const eph1Text = textBlock(eph1Chunks);
    assert.match(eph1Text, new RegExp(`Session=${eph1SessionId} `));
    assert.match(eph1Text, /Prompt="[^"]*ECHO_PROMPT Ephemeral edit 1"/);
    assert.doesNotMatch(eph1Text, /Prompt="[^"]*Main turn 1/, 'history is never replayed into the prompt text');
    assert.match(eph1Text, /DbText="[\s\S]*Main turn 1/, 'DSH history reaches the one-shot session through SQLite hydration');
    assert.deepEqual(sessionFiles(eph1SessionId), [], 'the one-shot session is removed from disk once closed');

    // Ephemeral call #2 with a diverging earlier prefix is just another one-shot session.
    const rawDivergedHistory = [
      { id: 'u-eph-1', role: 'user', content: [{ type: 'text', text: 'UNOFFLOADED RAW DERIVE MESSAGES PREFIX' }], source: { kind: 'user' } },
      mainHistory[1],
    ];
    const eph2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'high',
        sessionId: 'dsh-ephemeral-1',
        purpose: 'ephemeral',
        messages: [
          ...rawDivergedHistory,
          { id: 'eph-2', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Ephemeral edit 2' }], source: { kind: 'whisper-voice-edit' } },
        ],
        tools,
      }),
    );
    const eph2Finish = eph2Chunks.find((c) => c.type === 'finish');
    assert.equal(eph2Finish.reason.kind, 'stop');
    assert.notEqual(eph2Finish.replayState.response.acpSessionId, warmSessionId);
    assert.match(textBlock(eph2Chunks), /Prompt="[^"]*ECHO_PROMPT Ephemeral edit 2"/);

    // Main turn 2 (which does NOT contain eph-1/eph-2) continues warm on the untouched session.
    const t2Chunks = await collectChunks(
      adapter.stream({
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        reasoningEffort: 'high',
        sessionId: 'dsh-ephemeral-1',
        messages: [
          ...mainHistory,
          { id: 'u-eph-2', role: 'user', content: [{ type: 'text', text: 'ECHO_PROMPT Main turn 2 after edits' }], source: { kind: 'user' } },
        ],
        tools,
      }),
    );
    const t2Finish = t2Chunks.find((c) => c.type === 'finish');
    assert.equal(t2Finish.reason.kind, 'stop');
    assert.equal(
      t2Finish.replayState.response.acpSessionId,
      warmSessionId,
      'the main-line session stays warm after ephemeral calls',
    );
    const t2Text = textBlock(t2Chunks);
    assert.match(t2Text, new RegExp(`Session=${warmSessionId} Turn=2`));
    assert.match(t2Text, /Main turn 2 after edits/);
    assert.doesNotMatch(t2Text, /Main turn 1/);
  } finally {
    await adapter.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  }
});
