/**
 * Strict native `session/fork` parent resolution for `agy acp`.
 *
 * Only full-tail forks from a bound `agy` conversation are permitted, because
 * `agy acp`'s `session/fork` operates strictly from the parent session's latest
 * server-side state. Mid-conversation forks fail explicitly rather than faking
 * history via prompt injection.
 */

import type { Context } from '@deepseek-ai/cordis'
import type { SessionEvent, SessionId, SessionLogOffset } from '@deepseek-ai/dsh-session'
import type { SessionBindingStore } from './bindings.js'

export type NativeForkResolution =
  | { readonly ok: true; readonly parentAgySessionId: string }
  | { readonly ok: false; readonly reason: string }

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
 * Resolve the exact parent `agy` session id for a full-tail native fork.
 * Rejects mid-conversation cuts or unbound parents with a clear error reason.
 */
export async function resolveNativeForkParent(
  ctx: Context,
  bindings: SessionBindingStore,
  options: {
    readonly childSessionId: SessionId
    readonly seed: readonly SessionEvent[]
    readonly inheritedEventCount?: SessionLogOffset
    readonly parentSession?: SessionId
    readonly cwd?: string
  },
): Promise<NativeForkResolution> {
  const { childSessionId, seed, inheritedEventCount, parentSession, cwd } = options
  const cut = inheritedEventCount === undefined ? seed.length : Math.min(seed.length, Number(inheritedEventCount))
  const seedMsgIds = extractMessageIds(seed, cut)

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

  if (bestMatch === undefined) {
    return {
      ok: false,
      reason: 'Cannot fork: parent session has no bound agy acp conversation.',
    }
  }

  if (!bestMatch.isFullTail) {
    return {
      ok: false,
      reason: 'Mid-conversation fork is not supported: agy acp only supports native session/fork from the latest turn.',
    }
  }

  return {
    ok: true,
    parentAgySessionId: bestMatch.agySessionId,
  }
}
