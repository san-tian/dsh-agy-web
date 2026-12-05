/**
 * Fork resolution and mid-conversation seed-context formatting for `agy acp`.
 *
 * Strategy:
 * 1. Full-tail fork (forking from the latest state of a parent session bound to
 *    an `agy` conversation): uses `agy acp`'s native `session/fork` so Antigravity
 *    forks server-side with full native context and cache preservation.
 * 2. Mid-conversation fork (forking from an earlier turn/message where the parent
 *    has subsequent turns that must be discarded): `agy acp`'s `session/fork` does
 *    not accept a mid-history cut, so we cleanly start a fresh `session/new` and
 *    prepend a bounded transcript of the exact forked prefix to the first prompt.
 */

import type { Context } from '@deepseek-ai/cordis'
import type { ContentBlock } from '@deepseek-ai/dsh-llm'
import type { SessionEvent, SessionId, SessionLogOffset } from '@deepseek-ai/dsh-session'
import type { SessionBindingStore } from './bindings.js'

export type ForkPlan =
  | { readonly mode: 'native'; readonly parentAgySessionId: string; readonly fallbackPreamble: string }
  | { readonly mode: 'seed-replay'; readonly preamble: string }

const DEFAULT_MAX_PREAMBLE_CHARS = 48_000
const MAX_TOOL_OUTPUT_CHARS = 800

/** Extract the first human `user/message` id from a session event log. */
export function extractFirstUserMsgId(events: readonly SessionEvent[]): string | undefined {
  for (const event of events) {
    if (event.type === 'user/message' && event.data.source.kind === 'user') {
      return event.data.id
    }
  }
  return undefined
}

function extractMessageIds(events: readonly SessionEvent[], limit?: number): string[] {
  const end = limit === undefined ? events.length : Math.min(events.length, limit)
  const ids: string[] = []
  for (let i = 0; i < end; i += 1) {
    const event = events[i]
    if (event.type === 'user/message' && event.data.source.kind === 'user') {
      ids.push(`u:${event.data.id}`)
    } else if (event.type === 'assistant/message') {
      ids.push(`a:${event.data.message.id}`)
    }
  }
  return ids
}

function sharedPrefixLength(a: readonly string[], b: readonly string[]): number {
  const len = Math.min(a.length, b.length)
  let matched = 0
  for (let i = 0; i < len; i += 1) {
    if (a[i] !== b[i]) break
    matched += 1
  }
  return matched
}

function hasSubstantiveEventsAfter(events: readonly SessionEvent[], cut: number): boolean {
  for (let i = cut; i < events.length; i += 1) {
    const type = events[i].type
    if (type === 'user/message' || type === 'assistant/message' || type === 'tool/call') {
      return true
    }
  }
  return false
}

async function readSessionEvents(ctx: Context, sessionId: SessionId): Promise<readonly SessionEvent[] | undefined> {
  const live = ctx.sessions.get(sessionId)
  if (live !== undefined) return live.snapshotEvents()
  const persistence = ctx.get('sessionPersistence')
  if (persistence === undefined) return undefined
  try {
    const handle = await persistence.open(sessionId, 'read')
    try {
      const restored = await handle.read()
      return restored.events
    } finally {
      await handle.close()
    }
  } catch {
    return undefined
  }
}

/**
 * Format the inherited fork prefix events into a concise, bounded conversation
 * transcript used when a mid-conversation fork (or fallback) initializes a
 * fresh `agy acp` session.
 */
export function formatForkSeedContext(
  events: readonly SessionEvent[],
  inheritedEventCount?: SessionLogOffset,
  maxChars = DEFAULT_MAX_PREAMBLE_CHARS,
): string {
  const end = inheritedEventCount === undefined
    ? events.length
    : Math.min(events.length, Number(inheritedEventCount))

  const sections: string[] = []
  for (let i = 0; i < end; i += 1) {
    const event = events[i]
    if (event.type === 'session/end-seed') break
    if (event.type === 'user/message' && event.data.source.kind === 'user') {
      const text = event.data.content
        .filter((b): b is Extract<ContentBlock, { type: 'text' }> => b.type === 'text')
        .map(b => b.text)
        .join('\n')
        .trim()
      if (text.length > 0) {
        sections.push(`[User]\n${text}`)
      }
    } else if (event.type === 'assistant/message') {
      const parts: string[] = []
      for (const block of event.data.message.content) {
        if (block.type === 'text' && block.text.trim().length > 0) {
          parts.push(block.text.trim())
        } else if (block.type === 'tool-call') {
          parts.push(`[Tool Call: ${block.name}] ${block.arguments.slice(0, 300)}`)
        }
      }
      if (parts.length > 0) {
        sections.push(`[Assistant]\n${parts.join('\n')}`)
      }
    } else if (event.type === 'tool/result') {
      const out = event.data.message.content
        .filter((b): b is Extract<ContentBlock, { type: 'text' }> => b.type === 'text')
        .map(b => b.text)
        .join('\n')
        .trim()
      if (out.length > 0) {
        const truncated = out.length > MAX_TOOL_OUTPUT_CHARS
          ? `${out.slice(0, MAX_TOOL_OUTPUT_CHARS)}... (truncated)`
          : out
        sections.push(`[Tool Result${event.data.message.isError ? ' (error)' : ''}]\n${truncated}`)
      }
    }
  }

  if (sections.length === 0) return ''

  let body = sections.join('\n\n')
  if (body.length > maxChars) {
    const headBudget = Math.floor(maxChars * 0.25)
    const tailBudget = maxChars - headBudget - 64
    body = `${body.slice(0, headBudget)}\n\n[... earlier forked history omitted for length ...]\n\n${body.slice(body.length - tailBudget)}`
  }

  return [
    '<forked_conversation_history>',
    'This session was forked from an earlier conversation at the exact point below.',
    'Continue naturally from this context without repeating it.',
    '',
    body,
    '</forked_conversation_history>',
  ].join('\n')
}

/**
 * Determine whether a seeded/forked DSH session can use native `agy acp`
 * `session/fork` (full-tail fork) or should use seed-replay context (mid-turn
 * fork where later parent turns were discarded).
 */
export async function resolveForkPlan(
  ctx: Context,
  bindings: SessionBindingStore,
  options: {
    readonly childSessionId: SessionId
    readonly seed: readonly SessionEvent[]
    readonly inheritedEventCount?: SessionLogOffset
    readonly parentSession?: SessionId
    readonly cwd?: string
  },
): Promise<ForkPlan> {
  const { childSessionId, seed, inheritedEventCount, parentSession, cwd } = options
  const cut = inheritedEventCount === undefined ? seed.length : Math.min(seed.length, Number(inheritedEventCount))
  const fallbackPreamble = formatForkSeedContext(seed, inheritedEventCount)
  const seedMsgIds = extractMessageIds(seed, cut)

  // Candidate parent session ids to check, in priority order.
  const candidateIds: SessionId[] = []
  const seen = new Set<string>([childSessionId])
  const addCandidate = (id: string | undefined): void => {
    if (id === undefined || seen.has(id)) return
    seen.add(id)
    candidateIds.push(id as SessionId)
  }

  if (parentSession !== undefined) {
    addCandidate(parentSession)
  }

  const firstUserMsgId = extractFirstUserMsgId(seed)
  if (firstUserMsgId !== undefined) {
    for (const match of bindings.findAllByFirstUserMsgId(firstUserMsgId)) {
      addCandidate(match.dshSessionId)
    }
  }

  // Fallback scan over bindings in the same cwd (handles legacy bindings written before firstUserMsgId existed).
  if (candidateIds.length === 0) {
    for (const entry of bindings.listAll()) {
      if (cwd === undefined || entry.binding.cwd === cwd) {
        addCandidate(entry.dshSessionId)
      }
    }
  }

  let bestMatch: {
    readonly agySessionId: string
    readonly matchedLen: number
    readonly isFullTail: boolean
  } | undefined

  for (const candidateId of candidateIds) {
    const binding = bindings.get(candidateId)
    if (binding === undefined) continue
    const parentEvents = await readSessionEvents(ctx, candidateId)
    if (parentEvents === undefined || parentEvents.length === 0) continue

    const parentMsgIds = extractMessageIds(parentEvents)
    const matched = sharedPrefixLength(seedMsgIds, parentMsgIds)
    if (seedMsgIds.length > 0 && matched < seedMsgIds.length) continue

    // Check whether the parent has any turns/messages AFTER the fork cut.
    const isFullTail = !hasSubstantiveEventsAfter(parentEvents, cut)
    if (
      bestMatch === undefined
      || matched > bestMatch.matchedLen
      || (matched === bestMatch.matchedLen && isFullTail && !bestMatch.isFullTail)
    ) {
      bestMatch = {
        agySessionId: binding.agySessionId,
        matchedLen: matched,
        isFullTail,
      }
    }
  }

  if (bestMatch !== undefined && bestMatch.isFullTail) {
    return {
      mode: 'native',
      parentAgySessionId: bestMatch.agySessionId,
      fallbackPreamble,
    }
  }

  return {
    mode: 'seed-replay',
    preamble: fallbackPreamble,
  }
}
