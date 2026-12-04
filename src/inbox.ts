/**
 * Durable Agent Inbox projection and command facade compatible with
 * DeepSeek Harness Web UI queue management (`next-turn` / `next-step`).
 */

import type { MessageId } from '@deepseek-ai/dsh-llm'
import type { ProjectionDefinition } from '@deepseek-ai/dsh-session-projection'
import type { Session, SessionEvent, SessionEventMap, UserMessage } from '@deepseek-ai/dsh-session'
import type {
  AgentEventDispatch,
  Inbox as InboxContract,
  InboxState,
  InboxTarget,
  InboxWireState,
} from '@deepseek-ai/dsh-agent'
import { z } from 'zod'

const messages = z.array(z.custom<UserMessage>(
  value => typeof value === 'object' && value !== null && typeof Reflect.get(value, 'id') === 'string',
)).readonly()

const inboxProjectionSchema = z.object({
  'next-turn': messages,
  'next-step': messages,
}).readonly()

const inboxClaimSchema = z.object({
  pending: messages,
  interrupted: messages,
}).readonly()

const inboxStateSchema = z.object({
  queues: inboxProjectionSchema,
  claim: inboxClaimSchema,
}).readonly()

export type InboxProjectionState = z.infer<typeof inboxStateSchema>
type InboxSplice = SessionEventMap['agent/inbox/spliced']

function spliceQueue(inbox: InboxState, splice: InboxSplice, removedCount: number) {
  const { target, start, inserted } = splice
  const queue = inbox[target].slice()
  const removed = queue.splice(start, removedCount, ...inserted)
  const queues = { ...inbox, [target]: queue }
  const ids = new Set<MessageId>()
  for (const pending of [queues['next-turn'], queues['next-step']]) {
    for (const { id } of pending) {
      if (ids.has(id)) throw new Error(`message "${id}" is already pending`)
      ids.add(id)
    }
  }
  return { queues, removed }
}

function foldInboxSplice(state: InboxProjectionState, event: SessionEvent<'agent/inbox/spliced'>): InboxProjectionState {
  const { data: splice, seq } = event
  try {
    const { start, target, inserted, outcome } = splice
    const removedCount = splice.removedCount ?? 0
    const length = state.queues[target].length
    if (!Number.isSafeInteger(start) || start < 0 || start > length
      || !Number.isSafeInteger(removedCount) || removedCount < 0 || start + removedCount > length) {
      throw new Error('invalid inbox splice')
    }
    const { queues, removed } = spliceQueue(state.queues, splice, removedCount)
    if (removed.length === 0) return { ...state, queues }
    const { claim } = state
    if (outcome !== 'canceled') {
      return { queues, claim: { ...claim, pending: [...claim.pending, ...removed] } }
    }
    const discarded = new Set(removed.map(message => message.id))
    for (const { id } of inserted) discarded.delete(id)
    const keep = (message: UserMessage) => !discarded.has(message.id)
    return { queues, claim: { pending: claim.pending.filter(keep), interrupted: claim.interrupted.filter(keep) } }
  } catch (error: unknown) {
    throw new Error(`invalid persisted inbox splice at session seq ${seq}`, { cause: error })
  }
}

function toInboxWireState(state: InboxState): InboxWireState {
  return state as unknown as InboxWireState
}

export const inboxProjectionDefinition = {
  key: 'inbox',
  stateSchema: inboxStateSchema,
  init: (): InboxProjectionState => ({
    queues: { 'next-turn': [], 'next-step': [] },
    claim: { pending: [], interrupted: [] },
  }),
  apply(state: InboxProjectionState, event): InboxProjectionState {
    switch (event.type) {
      case 'agent/inbox/spliced':
        return foldInboxSplice(state, event)
      case 'step/start':
        if (state.claim.pending.length === 0) return state
        return { ...state, claim: { ...state.claim, pending: [] } }
      case 'turn/end': {
        const { pending, interrupted } = state.claim
        if (pending.length === 0 && interrupted.length === 0) return state
        return { ...state, claim: { pending: [], interrupted: event.data.reason.kind === 'interrupted' ? pending : [] } }
      }
      case 'session/end-seed': {
        const { pending, interrupted } = state.claim
        if (event.data.inherited !== true || (pending.length === 0 && interrupted.length === 0)) return state
        return { ...state, claim: { pending: [], interrupted: [] } }
      }
      default:
        return state
    }
  },
  wire: {
    viewSchema: inboxProjectionSchema as unknown as z.ZodType<InboxWireState>,
    view: ({ queues }) => toInboxWireState(queues),
  },
  stateVersion: 3,
} satisfies ProjectionDefinition<'inbox', InboxProjectionState>

export class AgyInbox implements InboxContract {
  private claimDiscarded = false

  constructor(
    private readonly readState: () => InboxProjectionState,
    private readonly session: Session,
    private readonly dispatch: AgentEventDispatch,
  ) {}

  get nextTurn(): readonly UserMessage[] {
    return this.readState().queues['next-turn']
  }

  get nextStep(): readonly UserMessage[] {
    return this.readState().queues['next-step']
  }

  get hasPending(): boolean {
    const { queues } = this.readState()
    return queues['next-turn'].length > 0 || queues['next-step'].length > 0
  }

  returnClaims(): void {
    if (!this.claimDiscarded) this.returnClaim('pending')
  }

  restoreInterrupted(): void {
    this.returnClaim('interrupted')
  }

  private returnClaim(source: keyof InboxProjectionState['claim']): void {
    const state = this.readState()
    const claims = state.claim[source]
    if (claims.length === 0) return
    const queued = new Set([...state.queues['next-turn'], ...state.queues['next-step']].map(message => message.id))
    this.splice('next-turn', 0, 0, claims.filter(message => !queued.has(message.id)))
  }

  clear(): void {
    this.claimDiscarded = true
    this.splice('next-step', 0, this.nextStep.length, [])
    this.splice('next-turn', 0, this.nextTurn.length, [])
  }

  claim(target: InboxTarget, turn: number): UserMessage[] {
    this.claimDiscarded = false
    const claimed = this.mutate('next-step', 0, this.nextStep.length, [], false)
    if (target === 'next-turn') claimed.push(...this.mutate('next-turn', 0, 1, [], false))
    for (const message of claimed) this.dispatch.emit('agent/inbox/claimed', { message, turn })
    return claimed
  }

  append(target: InboxTarget, message: UserMessage): void {
    this.splice(target, this.readState().queues[target].length, 0, [message])
  }

  prepend(target: InboxTarget, message: UserMessage): void {
    this.splice(target, 0, 0, [message])
  }

  replace(messageId: MessageId, newMessage: UserMessage): boolean {
    const location = this.locate(messageId)
    if (location === undefined) return false
    this.splice(location.target, location.index, 1, [newMessage])
    return true
  }

  remove(messageId: MessageId): boolean {
    const location = this.locate(messageId)
    if (location === undefined) return false
    this.splice(location.target, location.index, 1, [])
    return true
  }

  splice(
    target: InboxTarget,
    start: number,
    deleteCount: number,
    inserted: UserMessage[],
  ): UserMessage[] {
    return this.mutate(target, start, deleteCount, inserted, true)
  }

  private locate(messageId: MessageId): { target: InboxTarget; index: number } | undefined {
    const { queues } = this.readState()
    for (const target of ['next-turn', 'next-step'] as const) {
      const index = queues[target].findIndex(message => message.id === messageId)
      if (index >= 0) return { target, index }
    }
    return undefined
  }

  private mutate(
    target: InboxTarget,
    start: number,
    deleteCount: number,
    inserted: UserMessage[],
    discardRemoved: boolean,
  ): UserMessage[] {
    const { queues } = this.readState()
    const inbox = queues[target]
    const truncatedStart = Math.trunc(start)
    const offset = Number.isNaN(truncatedStart) ? 0 : truncatedStart
    const actualStart = offset < 0
      ? Math.max(inbox.length + offset, 0)
      : Math.min(offset, inbox.length)
    const truncatedDeleteCount = Math.trunc(deleteCount)
    const actualDeleteCount = Math.min(
      Math.max(Number.isNaN(truncatedDeleteCount) ? 0 : truncatedDeleteCount, 0),
      inbox.length - actualStart,
    )
    if (actualDeleteCount === 0 && inserted.length === 0) return []
    const outcome = discardRemoved && actualDeleteCount > 0 ? 'canceled' as const : undefined
    const splice: InboxSplice = {
      target,
      start: actualStart,
      ...(actualDeleteCount === 0 ? {} : { removedCount: actualDeleteCount }),
      inserted,
      ...(outcome === undefined ? {} : { outcome }),
    }
    const { removed } = spliceQueue(queues, splice, actualDeleteCount)
    const event = this.session.append('agent/inbox/spliced', splice)
    if (discardRemoved) {
      for (const message of removed) this.dispatch.emit('agent/inbox/discarded', { message })
    }
    for (const message of event.data.inserted) {
      this.dispatch.emit('agent/inbox/inserted', { message })
    }
    return removed
  }
}
