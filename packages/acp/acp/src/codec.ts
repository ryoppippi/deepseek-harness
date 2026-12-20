/**
 * Pure translation between the harness lifecycle and the automation-only ACP wire.
 * @module @deepseek-ai/dsh-acp/codec
 */

import type { StopReason, Usage } from '@agentclientprotocol/sdk'
import type { TokenUsage } from '@deepseek-ai/dsh-llm'
import type { TurnEndReason } from '@deepseek-ai/dsh-session'

/** Accumulated ACP token usage fields for one prompt across its model attempts. */
export interface AcpPromptUsage extends Usage {
  inputTokens: number
  outputTokens: number
  totalTokens: number
  cachedReadTokens?: number
  cachedWriteTokens?: number
  thoughtTokens?: number
}

function isCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

function safeSum(values: readonly number[]): number | undefined {
  let total = 0
  for (const value of values) {
    total += value
    if (!Number.isSafeInteger(total)) return undefined
  }
  return total
}

function combineOptionalBucket(
  total: AcpPromptUsage | undefined,
  existing: number | undefined,
  incoming: number | undefined,
): number | undefined {
  if (incoming === undefined) return undefined
  if (total === undefined) return incoming
  return existing === undefined ? undefined : existing + incoming
}

/**
 * Fold one model attempt's disjoint DSH token usage into an ACP prompt-usage total.
 *
 * DSH reports `inputTokens` as uncached input only, whereas ACP `Usage.inputTokens`
 * includes cached input. Counts, totals, and optional bucket completeness follow
 * `dsh-token-meter`: optional buckets are retained only when every settled attempt
 * reports them, and invalid or overflowing samples return `undefined` so the caller
 * omits `usage`.
 *
 * @param total - accumulated prompt usage so far, or undefined before the first metered attempt.
 * @param sample - provider-reported token usage from one settled model attempt.
 * @returns updated ACP prompt usage, or undefined when the sample or sum is invalid.
 */
export function addPromptUsage(
  total: AcpPromptUsage | undefined,
  sample: TokenUsage,
): AcpPromptUsage | undefined {
  const {
    inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens, reasoningTokens, totalTokens,
  } = sample
  if (!isCount(inputTokens) || !isCount(outputTokens)) return undefined
  if (cacheReadTokens !== undefined && !isCount(cacheReadTokens)) return undefined
  if (cacheWriteTokens !== undefined && !isCount(cacheWriteTokens)) return undefined
  if (reasoningTokens !== undefined && (!isCount(reasoningTokens) || reasoningTokens > outputTokens)) {
    return undefined
  }

  const knownPrompt = safeSum([
    inputTokens,
    cacheReadTokens ?? 0,
    cacheWriteTokens ?? 0,
  ])
  if (knownPrompt === undefined) return undefined

  let stepInput: number
  let stepTotal: number
  if (totalTokens !== undefined) {
    if (!isCount(totalTokens)) return undefined
    const exactPrompt = totalTokens - outputTokens
    if (exactPrompt < knownPrompt) return undefined
    if (cacheReadTokens !== undefined && cacheWriteTokens !== undefined && exactPrompt !== knownPrompt) {
      return undefined
    }
    stepInput = exactPrompt
    stepTotal = totalTokens
  } else {
    const derivedTotal = safeSum([knownPrompt, outputTokens])
    if (derivedTotal === undefined) return undefined
    stepInput = knownPrompt
    stepTotal = derivedTotal
  }

  const nextTotal = safeSum([total?.totalTokens ?? 0, stepTotal])
  if (nextTotal === undefined) return undefined
  const next: AcpPromptUsage = {
    inputTokens: (total?.inputTokens ?? 0) + stepInput,
    outputTokens: (total?.outputTokens ?? 0) + outputTokens,
    totalTokens: nextTotal,
  }
  const cachedReadTokens = combineOptionalBucket(total, total?.cachedReadTokens, cacheReadTokens)
  if (cachedReadTokens !== undefined) next.cachedReadTokens = cachedReadTokens
  const cachedWriteTokens = combineOptionalBucket(total, total?.cachedWriteTokens, cacheWriteTokens)
  if (cachedWriteTokens !== undefined) next.cachedWriteTokens = cachedWriteTokens
  const thoughtTokens = combineOptionalBucket(total, total?.thoughtTokens, reasoningTokens)
  if (thoughtTokens !== undefined) next.thoughtTokens = thoughtTokens
  return next
}

/**
 * Map a harness turn ending to ACP's terminal reason vocabulary.
 * @param reason - harness turn outcome.
 * @returns the closest legal ACP stop reason.
 */
export function turnEndToStopReason(reason: TurnEndReason): StopReason {
  switch (reason.kind) {
    case 'completed':
      return 'end_turn'
    case 'max-tokens':
      return 'max_tokens'
    // `cancelled` is reserved for explicit client cancellation (`session/cancel`)
    // and disposal, both settled out of band; a turn aborted by a hook or
    // another owner is ordinary quiescence and reports `end_turn`.
    case 'aborted':
      return 'end_turn'
    case 'interrupted':
      return 'cancelled'
    case 'blocked':
    case 'error':
      return 'end_turn'
    /* v8 ignore next 2 -- TurnEndReason is merge-extensible; every live-turn member is
     * handled above, and seed-only variants (`forked`) never end an ACP prompt turn. */
    default:
      return 'end_turn'
  }
}
