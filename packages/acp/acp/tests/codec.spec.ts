import { describe, expect, it } from 'vitest'
import type { TurnEndReason } from '@deepseek-ai/dsh-session'
import { addPromptUsage, turnEndToStopReason } from '../src/codec.ts'

describe('ACP codec', () => {
  it.each([
    [{ kind: 'completed' }, 'end_turn'],
    [{ kind: 'max-tokens' }, 'max_tokens'],
    [{ kind: 'aborted', reason: { kind: 'user' } }, 'end_turn'],
    [{ kind: 'interrupted' }, 'cancelled'],
    [{ kind: 'blocked' }, 'end_turn'],
    [{ kind: 'error', error: { message: 'failed', code: 'UNKNOWN' } }, 'end_turn'],
  ] satisfies Array<[TurnEndReason, string]>)('maps %o to %s', (reason, expected) => {
    expect(turnEndToStopReason(reason)).toBe(expected)
  })

  it('folds disjoint DSH input and cache buckets into ACP aggregate usage', () => {
    const first = addPromptUsage(undefined, {
      inputTokens: 120,
      outputTokens: 80,
      cacheReadTokens: 1_200,
      cacheWriteTokens: 40,
      reasoningTokens: 30,
      totalTokens: 1_440,
    })
    expect(first).toEqual({
      inputTokens: 1_360,
      outputTokens: 80,
      totalTokens: 1_440,
      cachedReadTokens: 1_200,
      cachedWriteTokens: 40,
      thoughtTokens: 30,
    })

    const combined = addPromptUsage(first, {
      inputTokens: 10,
      outputTokens: 15,
      cacheReadTokens: 500,
      cacheWriteTokens: 10,
      reasoningTokens: 5,
    })
    expect(combined).toEqual({
      inputTokens: 1_880,
      outputTokens: 95,
      totalTokens: 1_975,
      cachedReadTokens: 1_700,
      cachedWriteTokens: 50,
      thoughtTokens: 35,
    })

    // Dropping an optional bucket on a later attempt omits that incomplete aggregate.
    const partialBuckets = addPromptUsage(combined, {
      inputTokens: 2,
      outputTokens: 3,
      cacheReadTokens: 100,
    })
    expect(partialBuckets).toEqual({
      inputTokens: 1_982,
      outputTokens: 98,
      totalTokens: 2_080,
      cachedReadTokens: 1_800,
    })
  })

  it('omits incomplete optional buckets and preserves larger provider totals when a cache bucket is unknown', () => {
    const plain = addPromptUsage(undefined, { inputTokens: 5, outputTokens: 2 })
    expect(plain).toEqual({ inputTokens: 5, outputTokens: 2, totalTokens: 7 })

    const withUnattributedPrompt = addPromptUsage(plain, {
      inputTokens: 10,
      outputTokens: 5,
      cacheReadTokens: 8,
      totalTokens: 25,
    })
    expect(withUnattributedPrompt).toEqual({
      inputTokens: 25,
      outputTokens: 7,
      totalTokens: 32,
    })

    const withLaterOptionalBuckets = addPromptUsage(plain, {
      inputTokens: 3,
      outputTokens: 4,
      cacheWriteTokens: 6,
      reasoningTokens: 2,
    })
    expect(withLaterOptionalBuckets).toEqual({
      inputTokens: 14,
      outputTokens: 6,
      totalTokens: 20,
    })

    // When attempt 1 reported cache writes (40) and attempt 2 implies 2 unattributed
    // cache writes without reporting cacheWriteTokens, omit cachedWriteTokens instead of reporting 40.
    const firstWriteOnly = addPromptUsage(undefined, {
      inputTokens: 10,
      outputTokens: 5,
      cacheWriteTokens: 40,
      totalTokens: 55,
    })
    expect(addPromptUsage(firstWriteOnly, {
      inputTokens: 10,
      outputTokens: 5,
      cacheReadTokens: 8,
      totalTokens: 25,
    })).toEqual({
      inputTokens: 70,
      outputTokens: 10,
      totalTokens: 80,
    })
  })

  it('rejects negative, non-integer, contradictory, and overflowing counts', () => {
    const max = Number.MAX_SAFE_INTEGER
    expect(addPromptUsage(undefined, { inputTokens: -1, outputTokens: 2 })).toBeUndefined()
    expect(addPromptUsage(undefined, { inputTokens: 1, outputTokens: 1.5 })).toBeUndefined()
    expect(addPromptUsage(undefined, { inputTokens: Number.NaN, outputTokens: 1 })).toBeUndefined()
    expect(addPromptUsage(undefined, { inputTokens: 1, outputTokens: 1, cacheReadTokens: -2 })).toBeUndefined()
    expect(addPromptUsage(undefined, { inputTokens: 1, outputTokens: 1, cacheWriteTokens: Number.POSITIVE_INFINITY })).toBeUndefined()
    expect(addPromptUsage(undefined, { inputTokens: 1, outputTokens: 2, reasoningTokens: 3 })).toBeUndefined()
    expect(addPromptUsage(undefined, { inputTokens: 1, outputTokens: 2, reasoningTokens: -1 })).toBeUndefined()
    expect(addPromptUsage(undefined, { inputTokens: max, outputTokens: 0, cacheReadTokens: 1 })).toBeUndefined()
    expect(addPromptUsage(undefined, { inputTokens: max, outputTokens: 1 })).toBeUndefined()
    expect(addPromptUsage(undefined, { inputTokens: 10, outputTokens: 5, totalTokens: 14 })).toBeUndefined()
    expect(addPromptUsage(undefined, { inputTokens: 10, outputTokens: 5, totalTokens: -1 })).toBeUndefined()
    expect(addPromptUsage(undefined, {
      inputTokens: 10,
      outputTokens: 5,
      cacheReadTokens: 2,
      cacheWriteTokens: 3,
      totalTokens: 25,
    })).toBeUndefined()

    const nearMax = addPromptUsage(undefined, { inputTokens: max - 5, outputTokens: 5 })
    expect(nearMax).toEqual({ inputTokens: max - 5, outputTokens: 5, totalTokens: max })
    expect(addPromptUsage(nearMax, { inputTokens: 1, outputTokens: 0 })).toBeUndefined()
  })
})
