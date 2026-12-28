import crypto from 'node:crypto';
import fs from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { MCP_SERVER_NAME } from './mcp-bridge.js';
import {
  AGY_STEP_TYPE_MCP_TOOL,
  AGY_STEP_TYPE_PLANNER_RESPONSE,
  AGY_STEP_TYPE_USER_INPUT,
} from './trajectory-convert.js';
import type { ConvertedAgyStep } from './trajectory-convert.js';

/**
 * Official Gemini validator-bypass sentinel for replaying completed historical
 * tool calls / model turns that originated from non-Gemini providers (Claude,
 * DeepSeek, OpenAI) or compacted/aborted turns lacking a Google-issued binary
 * `thoughtSignature`.
 */
export const GEMINI_DUMMY_THOUGHT_SIGNATURE = 'skip_thought_signature_validator';

const AGY_STEP_STATUS_DONE = 3;
const AGY_SOURCE_MODEL = 2;
const AGY_SOURCE_USER = 4;

// Minimal Protobuf wire encoders (varint + length-delimited bytes/strings)
function encodeVarint(value: number | bigint): Buffer {
  let v = typeof value === 'bigint' ? value : BigInt(Math.max(0, Math.trunc(value)));
  const out: number[] = [];
  while (v >= 0x80n) {
    out.push(Number((v & 0x7fn) | 0x80n));
    v >>= 7n;
  }
  out.push(Number(v));
  return Buffer.from(out);
}

function pbVarint(fieldNumber: number, value: number | bigint): Buffer {
  return Buffer.concat([encodeVarint((fieldNumber << 3) | 0), encodeVarint(value)]);
}

function pbBytes(fieldNumber: number, payload: Buffer | string): Buffer {
  const buf = typeof payload === 'string' ? Buffer.from(payload, 'utf8') : payload;
  return Buffer.concat([encodeVarint((fieldNumber << 3) | 2), encodeVarint(buf.byteLength), buf]);
}

function encodeTimestamp(epochSeconds: number, nanos = 1_000_000): Buffer {
  return Buffer.concat([pbVarint(1, epochSeconds), pbVarint(2, nanos)]);
}

function encodeStepMetadata(opts: {
  trajectoryId: string;
  sessionId: string;
  stepIndex: number;
  source: number;
  executionId: string;
  epochSeconds: number;
  toolCallMsg?: Buffer;
}): Buffer {
  const stepRef = Buffer.concat([
    pbBytes(1, opts.trajectoryId),
    pbVarint(2, opts.stepIndex),
    pbBytes(4, opts.sessionId),
  ]);
  return Buffer.concat([
    pbBytes(1, encodeTimestamp(opts.epochSeconds)),
    pbVarint(3, opts.source),
    ...(opts.toolCallMsg ? [pbBytes(4, opts.toolCallMsg)] : []),
    pbBytes(12, opts.executionId),
    pbBytes(20, stepRef),
    pbBytes(35, crypto.randomUUID().replace(/-/g, '')),
  ]);
}

/**
 * Hydrate an `agy`-created SQLite session database (`<stateDir>/conversations/<sessionId>.db`)
 * with native multi-step trajectory records converted from DSH's `RequestMessage[]` history.
 * Only a freshly created, empty database is accepted (agy 1.6.4 creates it with zero steps on
 * `session/new`): an existing trajectory is never overwritten.
 */
export function hydrateAgyConversationDb(opts: {
  dbPath: string;
  sessionId: string;
  steps: readonly ConvertedAgyStep[];
}): { insertedRows: number } {
  if (opts.steps.length === 0) return { insertedRows: 0 };
  if (!fs.existsSync(opts.dbPath)) {
    throw new Error(`agy session database does not exist: ${opts.dbPath}`);
  }

  const db = new DatabaseSync(opts.dbPath);
  try {
    db.exec('PRAGMA busy_timeout = 3000;');
    const sigMsg = pbBytes(2, pbBytes(1, GEMINI_DUMMY_THOUGHT_SIGNATURE));
    const baseEpoch = Math.max(1, Math.floor(Date.now() / 1000) - opts.steps.length * 2 - 5);
    const insertStmt = db.prepare(
      'INSERT INTO steps (idx, step_type, status, has_subtrajectory, metadata, step_payload, step_format) VALUES (?, ?, ?, 0, ?, ?, 0)',
    );

    // The emptiness check sits inside the write transaction so nothing can add rows between
    // the check and the inserts; a failure before COMMIT is rolled back by `close()` in the `finally`.
    db.exec('BEGIN IMMEDIATE');
    const existingSteps = (db.prepare('SELECT COUNT(*) AS count FROM steps').get() as { count: number })
      .count;
    if (existingSteps > 0) {
      throw new Error(
        `refusing to hydrate agy session ${opts.sessionId}: database already holds ${existingSteps} steps`,
      );
    }
    const metaRow = db
      .prepare('SELECT trajectory_id FROM trajectory_meta LIMIT 1')
      .get() as { trajectory_id?: string } | undefined;
    const trajectoryId = metaRow?.trajectory_id || crypto.randomUUID();
    let rowIdx = 0;
    let executionId = crypto.randomUUID();

    for (const step of opts.steps) {
      const epochSeconds = baseEpoch + rowIdx;

      if (step.kind === 'user-input') {
        executionId = crypto.randomUUID();
        const meta = encodeStepMetadata({
          trajectoryId,
          sessionId: opts.sessionId,
          stepIndex: rowIdx,
          source: AGY_SOURCE_USER,
          executionId,
          epochSeconds,
        });
        const userBody = Buffer.concat([
          pbBytes(2, step.text),
          pbBytes(3, pbBytes(1, step.text)),
        ]);
        const payload = Buffer.concat([
          pbVarint(1, AGY_STEP_TYPE_USER_INPUT),
          pbVarint(4, AGY_STEP_STATUS_DONE),
          pbBytes(5, meta),
          pbBytes(19, userBody),
        ]);
        insertStmt.run(rowIdx++, AGY_STEP_TYPE_USER_INPUT, AGY_STEP_STATUS_DONE, meta, payload);
        continue;
      }

      if (step.kind === 'planner-text') {
        const meta = encodeStepMetadata({
          trajectoryId,
          sessionId: opts.sessionId,
          stepIndex: rowIdx,
          source: AGY_SOURCE_MODEL,
          executionId,
          epochSeconds,
        });
        const botId = `bot-${crypto.randomUUID()}`;
        const plannerBody = Buffer.concat([
          pbBytes(1, step.text),
          pbBytes(6, botId),
          pbBytes(8, step.text),
          pbVarint(12, 2),
          pbBytes(14, sigMsg),
        ]);
        const payload = Buffer.concat([
          pbVarint(1, AGY_STEP_TYPE_PLANNER_RESPONSE),
          pbVarint(4, AGY_STEP_STATUS_DONE),
          pbBytes(5, meta),
          pbBytes(20, plannerBody),
        ]);
        insertStmt.run(
          rowIdx++,
          AGY_STEP_TYPE_PLANNER_RESPONSE,
          AGY_STEP_STATUS_DONE,
          meta,
          payload,
        );
        continue;
      }

      if (step.kind === 'planner-tool-batch') {
        const encodedCalls = step.calls.map((call, callPos) =>
          Buffer.concat([
            pbBytes(1, call.callId),
            pbBytes(2, call.qualifiedAcpName),
            pbBytes(3, call.argumentsJson),
            // Gemini attaches thoughtSignature to the first parallel functionCall in a turn
            ...(callPos === 0 ? [pbBytes(7, sigMsg)] : []),
          ]),
        );

        const plannerMeta = encodeStepMetadata({
          trajectoryId,
          sessionId: opts.sessionId,
          stepIndex: rowIdx,
          source: AGY_SOURCE_MODEL,
          executionId,
          epochSeconds,
        });
        const botId = `bot-${crypto.randomUUID()}`;
        const plannerBody = Buffer.concat([
          pbBytes(6, botId),
          ...encodedCalls.map((tcBuf) => pbBytes(7, tcBuf)),
          pbVarint(12, 2),
        ]);
        const plannerPayload = Buffer.concat([
          pbVarint(1, AGY_STEP_TYPE_PLANNER_RESPONSE),
          pbVarint(4, AGY_STEP_STATUS_DONE),
          pbBytes(5, plannerMeta),
          pbBytes(20, plannerBody),
        ]);
        insertStmt.run(
          rowIdx++,
          AGY_STEP_TYPE_PLANNER_RESPONSE,
          AGY_STEP_STATUS_DONE,
          plannerMeta,
          plannerPayload,
        );

        for (let cIdx = 0; cIdx < step.calls.length; cIdx++) {
          const call = step.calls[cIdx]!;
          const tcBuf = encodedCalls[cIdx]!;
          const toolMeta = encodeStepMetadata({
            trajectoryId,
            sessionId: opts.sessionId,
            stepIndex: rowIdx,
            source: AGY_SOURCE_MODEL,
            executionId,
            epochSeconds: baseEpoch + rowIdx,
            toolCallMsg: tcBuf,
          });
          const mcpIdent = `${MCP_SERVER_NAME}/${call.mcpToolName}`;
          const mcpIdMsg = Buffer.concat([pbBytes(1, 'mcp'), pbBytes(2, mcpIdent)]);
          const field133 = pbBytes(
            2,
            Buffer.concat([
              pbBytes(1, mcpIdMsg),
              pbVarint(2, 1),
              pbBytes(5, 'mcp'),
              pbBytes(6, mcpIdent),
            ]),
          );
          const field140 = Buffer.concat([
            pbBytes(1, Buffer.concat([pbBytes(1, 'toolSummary'), pbBytes(2, call.toolSummary)])),
            pbBytes(2, pbBytes(1, call.outputText)),
          ]);
          const toolPayload = Buffer.concat([
            pbVarint(1, AGY_STEP_TYPE_MCP_TOOL),
            pbVarint(4, AGY_STEP_STATUS_DONE),
            pbBytes(5, toolMeta),
            pbBytes(133, field133),
            pbBytes(140, field140),
          ]);
          insertStmt.run(
            rowIdx++,
            AGY_STEP_TYPE_MCP_TOOL,
            AGY_STEP_STATUS_DONE,
            toolMeta,
            toolPayload,
          );
        }
      }
    }

    db.exec('COMMIT');
    return { insertedRows: rowIdx };
  } finally {
    db.close();
  }
}
