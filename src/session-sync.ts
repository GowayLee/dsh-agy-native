import crypto from 'node:crypto';
import type { ImageAttachmentRef } from '@deepseek-ai/dsh-attachment';
import type {
  ContentBlock,
  RequestMessage,
  ToolResultMessage,
} from '@deepseek-ai/dsh-llm';
import type {
  AcpPromptPart,
  AgyReplayMetadata,
  McpToolResultContentItem,
} from './types.js';

export type ImageBytesLoader = (
  ref: ImageAttachmentRef,
  signal?: AbortSignal,
) => Promise<{ base64: string; mimeType: string } | undefined>;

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

const THIRD_PARTY_PERSONA_LINE_RE =
  /^You are an? (?:AI|coding) (?:agent|assistant) powered by [^\n]+\.?\s*$/gim;

/** Strip third-party persona headers (including model-name banners that change on model switch). */
export function cleanSystemPromptText(rawSystemPrompt: string | undefined): string {
  return (rawSystemPrompt ?? '')
    .replace(THIRD_PARTY_PERSONA_LINE_RE, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function systemMessageText(msg: RequestMessage): string {
  return msg.content
    .filter((block): block is Extract<ContentBlock, { type: 'text' }> => block.type === 'text')
    .map((block) => block.text)
    .join('\n')
    .trim();
}

/**
 * Extract effective system prompt from `options.system` and `role: 'system'` messages.
 * Under `systemPromptUpdate: 'in-history'`, the latest `system` node holds the effective prompt
 * (and an empty latest node after cleared nodes means no active prompt).
 */
export function extractSystemPrompt(
  messages: readonly RequestMessage[],
  explicitSystem?: string,
  endExclusive = messages.length,
): string | undefined {
  const parts: string[] = [];
  if (explicitSystem?.trim()) {
    parts.push(explicitSystem.trim());
  }
  let latestSystemText: string | undefined;
  for (let i = 0; i < endExclusive; i++) {
    const msg = messages[i]!;
    if (msg.role !== 'system') continue;
    latestSystemText = systemMessageText(msg);
  }
  if (latestSystemText) {
    parts.push(latestSystemText);
  }
  return parts.length > 0 ? parts.join('\n\n') : undefined;
}

/**
 * Neutralize third-party agent persona headers and format DSH operational guidelines
 * for inclusion in the initial user turn (keeping `agy`'s `systemInstruction` 100% untouched).
 * Only the tool-routing constraint and the no-Artifact rule are injected; everything the
 * model needs about DSH tools already lives in their MCP descriptions.
 */
export function formatHarnessGuidelines(
  rawSystemPrompt: string | undefined,
  /** Encoded names of the DSH tools this request may call; `undefined` adds no routing section at all. */
  bridgeToolNames: readonly string[] | undefined,
): string | undefined {
  const cleaned = cleanSystemPromptText(rawSystemPrompt);

  const sections: string[] = [];
  if (bridgeToolNames) {
    const routing = [
      'Use only tools mounted by the DSH MCP server for this request. Do not call tools on ambient MCP servers, even when their names match.',
    ];
    if (bridgeToolNames.length === 0) {
      routing.push(
        'No DSH tools are available for this request. Do not generate Antigravity Artifacts under `brain/`; respond directly.',
      );
    } else {
      routing.push(
        `Direct calls available in this request: ${bridgeToolNames.map((name) => `mcp_dsh_${name}`).join(', ')}.`,
      );
      routing.push(
        'Do not generate Antigravity Artifacts under `brain/`; respond directly or use the `mcp_dsh_*` tools.',
      );
    }
    sections.push(routing.join(' '));
  }
  if (cleaned) {
    sections.push(cleaned);
  }
  if (sections.length === 0) return undefined;
  return `<workspace_guidelines>\n${sections.join('\n\n')}\n</workspace_guidelines>`;
}

const AMBIENT_SOURCE_KINDS = new Set([
  'runtime-context',
  'time-context',
  'skill-catalog',
  'agent-instructions',
  'user-approval',
  'model-selection',
  'working-directory',
  'plan-mode',
  'ptc-mode',
]);

/**
 * Passive ambient context snapshots injected alongside a turn, ordered before the active request.
 * DSH's structured `source` decides first; a user message without one (a one-shot input, or a
 * producer that attaches none) falls back to its `<system-reminder>` wrapper. Active non-human
 * triggers (`tool-jobs`, `subagent-settled`, `agent-message`, `schedule`, `goal`, `webhook`, etc.)
 * return `false` and remain primary turn inputs.
 */
export function isAmbientContextMessage(msg: RequestMessage): boolean {
  if (msg.role !== 'user') return false;
  if (msg.content.some((block) => block.type === 'image' || block.type === 'file')) return false;
  const src = (msg as { source?: { kind?: unknown; form?: unknown; slot?: unknown } }).source;
  if (src && typeof src === 'object' && typeof src.kind === 'string') {
    if (AMBIENT_SOURCE_KINDS.has(src.kind)) return true;
    if (src.form === 'snapshot' || src.form === 'catalog' || src.form === 'instructions') {
      return true;
    }
    if (src.kind === 'context-composition' && src.slot === 'background') {
      return true;
    }
    return false;
  }
  const trimmed = blocksToPlainText(msg.content).trimStart();
  return trimmed.startsWith('<system-reminder>');
}

/**
 * Text form of a non-image block in the vocabulary `computeHistoryPrefixDigest` hashes; the live
 * prompt reuses it so the two serializers cannot drift. Images differ by path and stay with callers.
 */
function serializeBlockText(block: Exclude<ContentBlock, { type: 'image' }>): string | undefined {
  switch (block.type) {
    case 'text':
      return block.text;
    case 'file':
      return `[File attached: ${block.attachment.name} (${block.attachment.bytes} bytes)]`;
    case 'tool-call':
      return `<tool_call id="${block.id}" name="${block.name}">${block.arguments}</tool_call>`;
    case 'tool-addition':
      return `[Tool activated: ${block.toolName}]`;
    case 'tool-removal':
      return `[Tool deactivated: ${block.toolName}]`;
    case 'reasoning':
      return undefined;
  }
}

/** Serialize content blocks of a message into deterministic text for digesting or replay. */
export function blocksToPlainText(blocks: readonly ContentBlock[]): string {
  const pieces: string[] = [];
  for (const block of blocks) {
    if (block.type === 'image') {
      pieces.push(
        `[Image ${block.offloaded ? 'offloaded' : 'attached'}: ${block.attachment.name ?? block.attachment.attachmentId} (${block.attachment.width}x${block.attachment.height})]`,
      );
      continue;
    }
    const text = serializeBlockText(block);
    if (text) pieces.push(text);
  }
  return pieces.join('\n');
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

// agy ACP 1.6.0 scans even passive context for standalone commands and appends
// them to the user's request (#7). Quote only known names, never arbitrary paths.
function quoteContextCommands(text: string): string {
  return text.replace(
    /(?<!\S)\/(?:goal|compact|schedule|browser|plan|grill-me|teamwork|learn|boost|agy-customizations|antigravity-guide|run-workflow|swarm|usage)(?!\S)/g,
    '`$&`',
  );
}

/**
 * Append `text` to the trailing text item (newline-separated) or start a new text item; empty text
 * starts an empty item but never touches an existing one. Prompt parts and MCP result items share
 * the text-or-image shape.
 */
function appendTextItem<Item extends AcpPromptPart | McpToolResultContentItem>(
  items: Item[],
  text: string,
): void {
  const last = items[items.length - 1];
  if (last?.type === 'text') {
    last.text = text ? (last.text ? `${last.text}\n${text}` : text) : last.text;
    return;
  }
  items.push({ type: 'text', text } as Item);
}

async function appendBlocksWithImages(
  promptParts: AcpPromptPart[],
  blocks: readonly ContentBlock[],
  loadImage?: ImageBytesLoader,
  signal?: AbortSignal,
): Promise<void> {
  for (const block of blocks) {
    if (block.type === 'image') {
      if (block.offloaded || !loadImage) {
        appendTextItem(
          promptParts,
          `[Image ${block.offloaded ? 'offloaded' : 'reference'}: ${block.attachment.name ?? block.attachment.attachmentId} (${block.attachment.width}x${block.attachment.height})]`,
        );
        continue;
      }
      const loaded = await loadImage(block.attachment, signal);
      if (loaded) {
        promptParts.push({
          type: 'image',
          data: loaded.base64,
          mimeType: loaded.mimeType,
        });
      } else {
        appendTextItem(
          promptParts,
          `[Image unavailable: ${block.attachment.name ?? block.attachment.attachmentId}]`,
        );
      }
      continue;
    }
    const text = serializeBlockText(block);
    if (text) appendTextItem(promptParts, text);
  }
}

/**
 * Convert a DSH `ToolResultMessage`'s blocks (including live images from e.g. `read_image`)
 * plus any mid-turn trailing messages into structured MCP `tools/call` content blocks.
 * Trailing notes are emitted in a separate content item so the tool output itself is never mutated.
 */
export async function buildMcpToolResultContent(opts: {
  content: readonly ContentBlock[];
  trailingNotes?: readonly string[];
  loadImage?: ImageBytesLoader;
  signal?: AbortSignal;
}): Promise<McpToolResultContentItem[]> {
  const items: McpToolResultContentItem[] = [];

  for (const block of opts.content) {
    if (block.type === 'text') {
      appendTextItem(items, block.text);
      continue;
    }

    if (block.type === 'image') {
      if (!block.offloaded && opts.loadImage) {
        const loaded = await opts.loadImage(block.attachment, opts.signal);
        if (loaded) {
          items.push({
            type: 'image',
            data: loaded.base64,
            mimeType: loaded.mimeType,
          });
          continue;
        }
      }
      const fallback = `[Image ${block.offloaded ? 'offloaded' : 'reference'}: ${block.attachment.name ?? block.attachment.attachmentId} (${block.attachment.width}x${block.attachment.height})]`;
      items.push({ type: 'text', text: fallback });
      continue;
    }

    const text = serializeBlockText(block);
    if (text) {
      items.push({ type: 'text', text });
    }
  }

  if (items.length === 0) {
    items.push({ type: 'text', text: '' });
  }

  if (opts.trailingNotes && opts.trailingNotes.length > 0) {
    items.push({
      type: 'text',
      text: `<dsh_context_note>\n${opts.trailingNotes.join('\n\n')}\n</dsh_context_note>`,
    });
  }

  return items;
}

/** Convert incremental tail messages into ACP prompt parts, placing ambient snapshots before primary inputs. */
export async function buildIncrementalPromptParts(opts: {
  tailMessages: readonly RequestMessage[];
  priorSystemPrompt?: string;
  loadImage?: ImageBytesLoader;
  signal?: AbortSignal;
}): Promise<AcpPromptPart[]> {
  const promptParts: AcpPromptPart[] = [];
  let effectiveCleanedSystem = cleanSystemPromptText(opts.priorSystemPrompt);
  let latestTailSystem: string | undefined;

  const primaryUserMessages: RequestMessage[] = [];
  const ambientSnapshots: string[] = [];

  for (const msg of opts.tailMessages) {
    if (msg.role === 'system') {
      latestTailSystem = cleanSystemPromptText(systemMessageText(msg));
      continue;
    }
    if (msg.role === 'developer') {
      const devText = blocksToPlainText(msg.content).trim();
      if (devText) {
        appendTextItem(promptParts, `<developer_context>\n${devText}\n</developer_context>`);
      }
      continue;
    }
    if (msg.role === 'user') {
      if (isAmbientContextMessage(msg)) {
        const plain = blocksToPlainText(msg.content).trim();
        if (plain) ambientSnapshots.push(plain);
      } else {
        primaryUserMessages.push(msg);
      }
      continue;
    }
    if (msg.role === 'assistant') {
      const asstText = blocksToPlainText(msg.content).trim();
      if (asstText) {
        appendTextItem(promptParts, `<prior_assistant_turn>\n${asstText}\n</prior_assistant_turn>`);
      }
      continue;
    }
    if (msg.role === 'tool') {
      const out = blocksToPlainText(msg.content);
      appendTextItem(
        promptParts,
        `<tool_result id="${msg.toolCallId}" status="${msg.isError ? 'error' : 'ok'}">\n${out}\n</tool_result>`,
      );
    }
  }

  if (latestTailSystem !== undefined && latestTailSystem !== effectiveCleanedSystem) {
    effectiveCleanedSystem = latestTailSystem;
    if (latestTailSystem) {
      appendTextItem(
        promptParts,
        `<workspace_guidelines_update>\n${latestTailSystem}\n</workspace_guidelines_update>`,
      );
    }
  }

  if (ambientSnapshots.length > 0) {
    appendTextItem(promptParts, `<runtime_context>\n${ambientSnapshots.join('\n\n')}\n</runtime_context>`);
  }

  // Protect injected text before appendTextItem can merge it with user input.
  for (const part of promptParts) {
    if (part.type === 'text') part.text = quoteContextCommands(part.text);
  }

  for (const userMsg of primaryUserMessages) {
    if (primaryUserMessages.length > 1) appendTextItem(promptParts, '<user_message>');
    await appendBlocksWithImages(promptParts, userMsg.content, opts.loadImage, opts.signal);
    if (primaryUserMessages.length > 1) appendTextItem(promptParts, '</user_message>');
  }

  if (promptParts.length === 0) {
    promptParts.push({ type: 'text', text: 'Continue.' });
  }
  return promptParts;
}

/**
 * Antigravity CLI (`agy`) hard-truncates any single `USER_INPUT` step at 192,000 UTF-8 bytes
 * when constructing the upstream model prompt. Keep individual `USER_INPUT` steps safely below it.
 */
export const MAX_USER_INPUT_STEP_BYTES = 176_000;

function sliceUtf8Head(buf: Buffer, maxBytes: number): string {
  if (maxBytes <= 0) return '';
  let end = Math.min(buf.byteLength, maxBytes);
  while (end > 0 && (buf[end]! & 0b1100_0000) === 0b1000_0000) {
    end--;
  }
  return buf.subarray(0, end).toString('utf8');
}

function sliceUtf8Tail(buf: Buffer, maxBytes: number): string {
  if (maxBytes <= 0) return '';
  let start = Math.max(0, buf.byteLength - maxBytes);
  while (start < buf.byteLength && (buf[start]! & 0b1100_0000) === 0b1000_0000) {
    start++;
  }
  return buf.subarray(start).toString('utf8');
}

export function truncateUtf8Middle(text: string, maxBytes: number): string {
  if (maxBytes <= 0) return '';
  const buf = Buffer.from(text, 'utf8');
  if (buf.byteLength <= maxBytes) return text;
  const omitted = buf.byteLength - maxBytes;
  const marker = `\n... [truncated ${omitted} bytes for step budget] ...\n`;
  const markerBytes = Buffer.byteLength(marker, 'utf8');
  if (maxBytes <= markerBytes + 32) {
    return sliceUtf8Tail(buf, maxBytes);
  }
  const keepBytes = maxBytes - markerBytes;
  const headBytes = Math.floor(keepBytes * 0.6);
  const tailBytes = keepBytes - headBytes;
  return sliceUtf8Head(buf, headBytes) + marker + sliceUtf8Tail(buf, tailBytes);
}

/**
 * Build prompt parts for the first turn of a brand-new session (no prior completed turns).
 * Multi-turn history is always hydrated natively into `agy`'s SQLite trajectory DB, never
 * flattened into an XML `<conversation_history>` text blob.
 */
export async function buildInitialTurnPromptParts(opts: {
  messages: readonly RequestMessage[];
  systemPrompt: string | undefined;
  bridgeToolNames?: readonly string[];
  loadImage?: ImageBytesLoader;
  signal?: AbortSignal;
}): Promise<AcpPromptPart[]> {
  const promptParts: AcpPromptPart[] = [];
  const effectiveSystem = opts.systemPrompt;
  const guidelines = formatHarnessGuidelines(effectiveSystem, opts.bridgeToolNames);
  if (guidelines) {
    appendTextItem(promptParts, quoteContextCommands(guidelines));
  }

  const nonSystem = opts.messages.filter((message) => message.role !== 'system');
  if (nonSystem.length === 0) {
    if (promptParts.length === 0) promptParts.push({ type: 'text', text: 'Hello.' });
    return promptParts;
  }

  const currentParts = await buildIncrementalPromptParts({
    tailMessages: nonSystem,
    priorSystemPrompt: effectiveSystem,
    loadImage: opts.loadImage,
    signal: opts.signal,
  });
  promptParts.push(...currentParts);
  return fitPromptPartsToStepBudget(promptParts);
}

/** An earlier segment is only kept in part when the remainder is more than this; slivers go. */
const MIN_KEPT_SEGMENT_BYTES = 96;

/**
 * Keep a first-turn prompt inside `agy`'s per-step truncation budget (`agy` cuts a
 * `USER_INPUT` step at 192,000 bytes silently; this plugin stays below with 176,000).
 * Earlier context (guidelines, ambient snapshots, preceding inputs) is cut first, always with
 * an explicit notice; the latest input keeps its tail and only loses its middle when it alone
 * exceeds the budget.
 */
export function fitPromptPartsToStepBudget(promptParts: readonly AcpPromptPart[]): AcpPromptPart[] {
  const textBytes = (part: AcpPromptPart) => (part.type === 'text' ? Buffer.byteLength(part.text, 'utf8') : 0);
  const totalBytes = promptParts.reduce((sum, part) => sum + textBytes(part), 0);
  if (totalBytes <= MAX_USER_INPUT_STEP_BYTES) return [...promptParts];

  const notice = `[dsh-agy-native: input exceeded agy's ${MAX_USER_INPUT_STEP_BYTES}-byte step limit by ${totalBytes - MAX_USER_INPUT_STEP_BYTES} bytes; context was cut to fit, the latest input is kept]\n`;
  const budgetBytes = MAX_USER_INPUT_STEP_BYTES - Buffer.byteLength(notice, 'utf8');
  let latestTextIndex = -1;
  for (let i = 0; i < promptParts.length; i++) if (promptParts[i]!.type === 'text') latestTextIndex = i;
  // The latest input's bytes are reserved first; only when it alone exceeds the budget does its
  // middle go.
  const latestBytes = latestTextIndex < 0 ? 0 : textBytes(promptParts[latestTextIndex]!);
  const latestBudget = Math.min(latestBytes, budgetBytes);
  let remainingBytes = budgetBytes - latestBudget;

  const kept: AcpPromptPart[] = [{ type: 'text', text: notice }];
  promptParts.forEach((part, index) => {
    if (part.type !== 'text') {
      kept.push(part);
      return;
    }
    if (index === latestTextIndex) {
      kept.push({ type: 'text', text: truncateUtf8Middle(part.text, latestBudget) });
      return;
    }
    const bytes = textBytes(part);
    if (bytes <= remainingBytes) {
      remainingBytes -= bytes;
      kept.push(part);
      return;
    }
    // Not enough room for this earlier segment: keep what fits (never a sliver), drop the rest.
    if (remainingBytes > MIN_KEPT_SEGMENT_BYTES) {
      kept.push({ type: 'text', text: truncateUtf8Middle(part.text, remainingBytes) });
    }
    remainingBytes = 0;
  });
  return kept;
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
