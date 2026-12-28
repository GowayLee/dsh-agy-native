import crypto from 'node:crypto';
import type {
  ContentBlock,
  RequestMessage,
  ToolResultMessage,
} from '@deepseek-ai/dsh-llm';
import {
  blocksToPlainText,
  cleanSystemPromptText,
  extractSystemPrompt,
  isAmbientContextMessage,
  systemMessageText,
} from './session-sync.js';
import type { AgyReplayMetadata } from './types.js';

export function extractReplayMetadata(msg: RequestMessage): AgyReplayMetadata | undefined {
  if (msg.role !== 'assistant') return undefined;
  const replay = msg.source.replayState as
    | { response?: unknown }
    | undefined;
  const raw = replay?.response;
  if (!raw || typeof raw !== 'object') return undefined;
  const candidate = raw as Partial<AgyReplayMetadata>;
  if (candidate.version !== 1 || typeof candidate.acpSessionId !== 'string') return undefined;
  return candidate as AgyReplayMetadata;
}

function appendHashedField(hash: crypto.Hash, tag: string, value: string): void {
  hash.update(tag);
  hash.update('\0');
  hash.update(String(Buffer.byteLength(value, 'utf8')));
  hash.update('\0');
  hash.update(value);
  hash.update('\0');
}

/**
 * Compute a deterministic digest over the entire prefix `[0, endExclusive)` (including cleaned
 * `system` instructions, `developer` context, `user` messages/snapshots, `assistant` turns, and
 * `tool` results).
 *
 * Stripping third-party model-name persona lines from `system` ensures hot model switching keeps
 * an identical prefix digest, while any genuine prefix mutation (compaction, tool-result pruning,
 * image offload, rewind, or in-place instruction replacement) deterministically triggers a clean rebuild.
 */
export function computeHistoryPrefixDigest(
  messages: readonly RequestMessage[],
  endExclusive = messages.length,
  explicitSystem?: string,
): string {
  const hash = crypto.createHash('sha256');

  const cleanedExplicit = cleanSystemPromptText(explicitSystem);
  if (cleanedExplicit) {
    appendHashedField(hash, 'explicit-system', cleanedExplicit);
  }

  for (let i = 0; i < endExclusive; i++) {
    const msg = messages[i]!;

    if (msg.role === 'system') {
      const cleaned = cleanSystemPromptText(systemMessageText(msg));
      if (cleaned) {
        appendHashedField(hash, 'system', cleaned);
      }
      continue;
    }

    if (msg.role === 'developer') {
      const plain = blocksToPlainText(msg.content).trim();
      if (plain) {
        appendHashedField(hash, 'developer', plain);
      }
      continue;
    }

    if (msg.role === 'user') {
      const plain = blocksToPlainText(msg.content).trim();
      if (!plain) continue;
      appendHashedField(hash, 'user', plain);
      continue;
    }

    if (msg.role === 'assistant') {
      const plain = blocksToPlainText(msg.content);
      appendHashedField(hash, 'assistant', plain);
      continue;
    }

    if (msg.role === 'tool') {
      const plain = blocksToPlainText(msg.content);
      const id = msg.toolCallId;
      const status = msg.isError ? '1' : '0';
      hash.update('tool\0');
      hash.update(String(Buffer.byteLength(id, 'utf8')));
      hash.update('\0');
      hash.update(id);
      hash.update('\0');
      hash.update(status);
      hash.update('\0');
      hash.update(String(Buffer.byteLength(plain, 'utf8')));
      hash.update('\0');
      hash.update(plain);
      hash.update('\0');
    }
  }

  return hash.digest('hex').slice(0, 24);
}

function hasMutatedHistoryPrefix(
  messages: readonly RequestMessage[],
  endExclusive: number,
  expectedPrefixDigest?: string,
  anchorPrefixDigest?: string,
  explicitSystem?: string,
): boolean {
  // The two expectations disagree, so no digest of the current prefix can satisfy both.
  if (expectedPrefixDigest && anchorPrefixDigest && expectedPrefixDigest !== anchorPrefixDigest) return true;
  const expected = expectedPrefixDigest ?? anchorPrefixDigest;
  if (!expected) return false;
  return computeHistoryPrefixDigest(messages, endExclusive, explicitSystem) !== expected;
}

export interface PendingToolResolution {
  toolCallId: string;
  content: readonly ContentBlock[];
  isError?: boolean;
  trailingNotes?: readonly string[];
}

export type SessionSyncDecision =
  | {
      kind: 'resolve-pending-tools';
      resolutions: PendingToolResolution[];
    }
  | {
      kind: 'warm-incremental';
      tailMessages: RequestMessage[];
      priorSystemPrompt?: string;
    }
  | {
      kind: 'resume-incremental';
      resumeAcpSessionId: string;
      tailMessages: RequestMessage[];
      priorSystemPrompt?: string;
    }
  | {
      kind: 'cold-full-replay';
      reason: string;
    };

/**
 * Deterministic 3-way synchronization state machine between DSH's `options.messages` and an ACP session:
 * 1. `resolve-pending-tools`: settle dispatched MCP tool calls with multimodal content + trailing notes.
 * 2. `warm-incremental` / `resume-incremental`: prefix unchanged and the session resumable -> send only tail additions.
 * 3. `cold-full-replay`: prefix mutated/compacted or no resumable anchor -> open fresh session and hydrate native SQLite trajectory.
 *
 * Auxiliary requests (compaction, ephemeral queries, titles) never reach this planner against a
 * conversation session: they run on their own one-shot session with `allowResumeFromReplay: false`.
 */
export function planSessionSync(opts: {
  messages: readonly RequestMessage[];
  explicitSystem?: string;
  activeAcpSessionId?: string;
  lastToolsFingerprint?: string;
  currentToolsFingerprint: string;
  lastHistoryPrefixDigest?: string;
  pendingToolCallIds: ReadonlySet<string>;
  allowResumeFromReplay: boolean;
  dshSessionId?: string;
  /**
   * Digest of the last step each ACP session synced (persisted across idle reclaim and
   * restarts). A replay anchor older than that means DSH rewound in place.
   */
  syncedPrefixDigestOf?: (acpSessionId: string) => string | undefined;
}): SessionSyncDecision {
  const { messages, pendingToolCallIds } = opts;

  // 1. Mid-turn suspended MCP tool calls: match dispatched ToolResultMessages by toolCallId
  if (pendingToolCallIds.size > 0 && opts.activeAcpSessionId) {
    const resultByCallId = new Map<string, ToolResultMessage>();
    const trailingNotes: string[] = [];

    // Scan from the last assistant message carrying any of the dispatched pending toolCallIds
    let toolTurnStartIdx = -1;
    for (let i = messages.length - 1; i >= 0; i--) {
      const msg = messages[i]!;
      if (
        msg.role === 'assistant' &&
        msg.content.some((block) => block.type === 'tool-call' && pendingToolCallIds.has(block.id))
      ) {
        toolTurnStartIdx = i;
        break;
      }
    }

    if (toolTurnStartIdx >= 0) {
      for (let i = toolTurnStartIdx + 1; i < messages.length; i++) {
        const msg = messages[i]!;
        if (msg.role === 'tool' && pendingToolCallIds.has(msg.toolCallId)) {
          resultByCallId.set(msg.toolCallId, msg);
        } else if (msg.role === 'developer' || msg.role === 'user') {
          const text = blocksToPlainText(msg.content).trim();
          if (text) trailingNotes.push(text);
        } else if (msg.role === 'system') {
          const priorSys = cleanSystemPromptText(
            extractSystemPrompt(messages, opts.explicitSystem, toolTurnStartIdx),
          );
          const nextSys = cleanSystemPromptText(systemMessageText(msg));
          if (nextSys && nextSys !== priorSys) {
            trailingNotes.push(nextSys);
          }
        }
      }

      if (resultByCallId.size > 0) {
        const toolTurnReplay = extractReplayMetadata(messages[toolTurnStartIdx]!);
        if (
          hasMutatedHistoryPrefix(
            messages,
            toolTurnStartIdx,
            opts.lastHistoryPrefixDigest ?? toolTurnReplay?.historyPrefixDigest,
            toolTurnReplay?.historyPrefixDigest,
            opts.explicitSystem,
          )
        ) {
          return { kind: 'cold-full-replay', reason: 'history-prefix-mutated-or-compacted' };
        }

        const readyIds = [...pendingToolCallIds].filter((id) => resultByCallId.has(id));
        const resolutions: PendingToolResolution[] = readyIds.map((id, idx) => {
          const toolMsg = resultByCallId.get(id)!;
          const isLast = idx === readyIds.length - 1;
          return {
            toolCallId: id,
            content: toolMsg.content,
            isError: toolMsg.isError,
            ...(isLast && trailingNotes.length > 0 ? { trailingNotes } : {}),
          };
        });
        return { kind: 'resolve-pending-tools', resolutions };
      }
    }
    // If DSH aborted/rewound past the pending tool calls, fall through to cold replay
    return { kind: 'cold-full-replay', reason: 'pending-tool-mismatch-or-rewind' };
  }

  // The latest assistant message synced with an ACP session is the anchor everything else is measured from.
  let anchorIdx = -1;
  let anchorReplay: AgyReplayMetadata | undefined;

  for (let i = messages.length - 1; i >= 0; i--) {
    const replay = extractReplayMetadata(messages[i]!);
    if (replay && (!opts.activeAcpSessionId || replay.acpSessionId === opts.activeAcpSessionId)) {
      anchorIdx = i;
      anchorReplay = replay;
      break;
    }
  }

  if (!anchorReplay) {
    return { kind: 'cold-full-replay', reason: 'no-prior-synced-anchor' };
  }

  const isWarmSession = anchorReplay.acpSessionId === opts.activeAcpSessionId;

  const effectiveToolsFp = isWarmSession
    ? (opts.lastToolsFingerprint ?? anchorReplay.toolsFingerprint)
    : anchorReplay.toolsFingerprint;
  const toolsChanged = Boolean(
    effectiveToolsFp && effectiveToolsFp !== opts.currentToolsFingerprint,
  );

  const tailMessages = messages.slice(anchorIdx + 1);
  if (tailMessages.length === 0) {
    return { kind: 'cold-full-replay', reason: 'empty-incremental-tail' };
  }

  const expectedPrefixDigest = isWarmSession
    ? (opts.lastHistoryPrefixDigest ?? anchorReplay.historyPrefixDigest)
    : anchorReplay.historyPrefixDigest;
  if (
    hasMutatedHistoryPrefix(
      messages,
      anchorIdx,
      expectedPrefixDigest,
      anchorReplay.historyPrefixDigest,
      opts.explicitSystem,
    )
  ) {
    return { kind: 'cold-full-replay', reason: 'history-prefix-mutated-or-compacted' };
  }

  const priorSystemPrompt = extractSystemPrompt(messages, opts.explicitSystem, anchorIdx + 1);

  if (isWarmSession && !toolsChanged) {
    return {
      kind: 'warm-incremental',
      tailMessages,
      priorSystemPrompt,
    };
  }

  // Forks carry a parent's dshSessionId and must not mutate the parent's ACP session.
  // Legacy envelopes recorded before dshSessionId existed (undefined) remain resumable.
  // When active tool declarations change mid-session, `resume-incremental` closes the old
  // per-session worker and reloads the same `acpSessionId` with the updated MCP catalog.
  const sameOrLegacyDshSession =
    !anchorReplay.dshSessionId || anchorReplay.dshSessionId === opts.dshSessionId;
  const resumableAcpSessionId = isWarmSession
    ? opts.activeAcpSessionId
    : opts.allowResumeFromReplay
      ? anchorReplay.acpSessionId
      : undefined;

  const anchorHadToolCalls = messages[anchorIdx]!.content.some(
    (block) => block.type === 'tool-call',
  );
  const tailHasNewUserTurn = tailMessages.some(
    (message) => message.role === 'user' && !isAmbientContextMessage(message),
  );

  // An aborted tool turn followed by a new user turn still resumes the same `acpSessionId`; the
  // trajectory agy holds is left untouched. Only a crashed mid-tool turn awaiting its own live
  // tool resolution (no new user turn yet) rebuilds cold.
  if (
    resumableAcpSessionId &&
    sameOrLegacyDshSession &&
    (!anchorHadToolCalls || tailHasNewUserTurn)
  ) {
    // agy's trajectory holds every step up to the last one synced; an anchor behind it means the
    // history was rewound, and resuming would replay the discarded turns to the model.
    const syncedDigest = isWarmSession ? undefined : opts.syncedPrefixDigestOf?.(resumableAcpSessionId);
    if (syncedDigest !== undefined && syncedDigest !== anchorReplay.historyPrefixDigest) {
      return { kind: 'cold-full-replay', reason: 'history-rewound-behind-acp-trajectory' };
    }
    return {
      kind: 'resume-incremental',
      resumeAcpSessionId: resumableAcpSessionId,
      tailMessages,
      priorSystemPrompt,
    };
  }

  return {
    kind: 'cold-full-replay',
    reason: toolsChanged ? 'tool-declarations-changed' : 'worker-restarted-without-resume',
  };
}
