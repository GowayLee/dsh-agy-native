import { ToolCallId } from '@deepseek-ai/dsh-llm';
import type { StreamChunk } from '@deepseek-ai/dsh-llm';
import type { PendingMcpToolCall } from './types.js';

/** Opens and closes the DSH stream blocks of one turn as agy's thought / text / staged tool calls arrive. */
export class TurnChunkEmitter {
  #nextBlockIndex = 0;
  #hasVisibleText = false;
  #pendingLeadingWhitespace = '';
  #openBlock?: { index: number; type: 'reasoning' | 'text'; text: string };

  get hasVisibleText(): boolean {
    return this.#hasVisibleText;
  }

  onThought(text: string): StreamChunk[] {
    const chunks: StreamChunk[] = [];
    if (!this.#hasVisibleText) this.#pendingLeadingWhitespace = '';
    if (this.#openBlock && this.#openBlock.type !== 'reasoning') {
      chunks.push(this.closeOpenBlock()!);
    }
    if (!this.#openBlock) {
      this.#openBlock = { index: this.#nextBlockIndex++, type: 'reasoning', text: '' };
      chunks.push({ type: 'block-start', index: this.#openBlock.index, blockType: 'reasoning' });
    }
    this.#openBlock.text += text;
    chunks.push({ type: 'reasoning-delta', index: this.#openBlock.index, text });
    return chunks;
  }

  onText(text: string): StreamChunk[] {
    if (!this.#hasVisibleText) {
      if (text.trim().length === 0) {
        this.#pendingLeadingWhitespace += text;
        return [];
      }
      this.#hasVisibleText = true;
    }
    const textChunk =
      this.#pendingLeadingWhitespace.length > 0 ? this.#pendingLeadingWhitespace + text : text;
    this.#pendingLeadingWhitespace = '';
    const chunks: StreamChunk[] = [];
    if (this.#openBlock && this.#openBlock.type !== 'text') {
      chunks.push(this.closeOpenBlock()!);
    }
    if (!this.#openBlock) {
      this.#openBlock = { index: this.#nextBlockIndex++, type: 'text', text: '' };
      chunks.push({ type: 'block-start', index: this.#openBlock.index, blockType: 'text' });
    }
    this.#openBlock.text += textChunk;
    chunks.push({ type: 'text-delta', index: this.#openBlock.index, text: textChunk });
    return chunks;
  }

  closeOpenBlock(): StreamChunk | undefined {
    if (!this.#openBlock) return undefined;
    const chunk: StreamChunk = {
      type: 'block-end',
      index: this.#openBlock.index,
      block:
        this.#openBlock.type === 'reasoning'
          ? { type: 'reasoning', text: this.#openBlock.text }
          : { type: 'text', text: this.#openBlock.text },
    };
    this.#openBlock = undefined;
    return chunk;
  }

  /** DSH tool-call blocks for calls this step just claimed from the mailbox. */
  onToolCalls(calls: readonly PendingMcpToolCall[]): StreamChunk[] {
    const chunks: StreamChunk[] = [];
    const closed = this.closeOpenBlock();
    if (closed) chunks.push(closed);
    for (const call of calls) {
      const idx = this.#nextBlockIndex++;
      const callId = ToolCallId(call.toolCallId);
      chunks.push({ type: 'block-start', index: idx, blockType: 'tool-call' });
      chunks.push({
        type: 'tool-call-delta',
        index: idx,
        id: callId,
        name: call.toolName,
        argumentsDelta: call.argumentsJson,
      });
      chunks.push({
        type: 'block-end',
        index: idx,
        block: {
          type: 'tool-call',
          id: callId,
          name: call.toolName,
          arguments: call.argumentsJson,
        },
      });
    }
    return chunks;
  }

  resetLeadingWhitespace(): void {
    this.#pendingLeadingWhitespace = '';
  }
}
