/**
 * DeepSeek Harness `Agent` driver backed 100% by Google Antigravity (`agy acp`).
 *
 * Uses zero DSH system prompts, zero DSH tools, and zero DSH LLM calls.
 * Every user prompt is forwarded directly to `agy acp`, while ACP streaming
 * chunks, thoughts, tool calls, tool results, usage, titles, and permission
 * requests are projected into native DSH `SessionEvent`s and live frames.
 *
 * Background-task & parallel-tool resilience:
 * - `TurnStreamController` enforces DSH v4 step/tool invariants under arbitrary
 *   parallel or interleaved tool calls (deferring post-commit chunks until all
 *   advertised tools in the current step settle, then draining into step + 1).
 * - Persistent session-lifetime `onSessionUpdate` subscription automatically
 *   captures unsolicited post-turn background task / subagent / timer wakeups.
 * - `ingestExternalUpdates()` appends external `agy` updates directly onto a
 *   live idle DSH session so open browser tabs update in real time over SSE.
 */

import type { Context } from '@deepseek-ai/cordis'
import {
  AgentModel,
  agentEvents,
  type Agent,
  type AgentCancelCause,
  type AgentEventDispatch,
  type AgentOptions,
  type AgentStatus,
  type AssistantStreamFrame,
  type CancelOptions,
  type InboxTarget,
  type ModelSelectionProjectionState,
} from '@deepseek-ai/dsh-agent'
import { brandString } from '@deepseek-ai/dsh-brand'
import {
  createAssistantMessage,
  createToolResultMessage,
  errorChain,
  fileHandleText,
  type ContentBlock,
  type TokenUsage,
  type ToolCallId,
} from '@deepseek-ai/dsh-llm'
import { createScope, type Scope } from '@deepseek-ai/dsh-scope'
import type { Session, SessionId, SessionSeq, TurnEndReason, UserMessage } from '@deepseek-ai/dsh-session'
import { SessionTitleProviderId, truncateTitleUtf8 } from '@deepseek-ai/dsh-session-title'
import type { ApprovalOutcome } from '@deepseek-ai/dsh-user-approval'
import type {
  AcpPermissionOption,
  AcpPermissionOutcome,
  AcpPermissionRequestParams,
  AcpPromptContentBlock,
  AcpSessionUpdate,
  AcpToolCallUpdate,
  AcpUsage,
  AgyAcpClient,
} from './acp-client.js'
import { AGY_PROVIDER_ID, type AgyLlmAdapter } from './agy-llm-adapter.js'
import { AssistantStreamAttempt } from './assistant-stream.js'
import type { SessionBindingStore } from './bindings.js'
import { extractFirstUserMsgId, formatForkSeedContext, type ForkPlan } from './fork.js'
import { appendUpdatesToSession, type LiveSessionIngestor } from './history-sync.js'
import { AgyInbox, type InboxProjectionState } from './inbox.js'

export interface AgyAgentProjections {
  readonly modelSelection: () => ModelSelectionProjectionState
  readonly inbox: () => InboxProjectionState
}

export interface AgyAgentDeps {
  readonly client: AgyAcpClient
  readonly llmAdapter: AgyLlmAdapter
  readonly bindings: SessionBindingStore
  readonly forkPlan?: ForkPlan
  readonly onModelsDiscovered: (
    models: readonly { modelId: string; name: string; description?: string }[],
    currentModelId?: string,
  ) => void
}

type Phase =
  | { kind: 'idle'; lastTurn: number }
  | { kind: 'maintenance'; abort: AbortController; lastTurn: number; wakeRequested: boolean }
  | { kind: 'running'; abort: AbortController; turn: number; step: number; wakeRequested: boolean }

const BACKGROUND_QUIESCENCE_MS = 2000

function abortedCancelCause(signal: AbortSignal): AgentCancelCause | undefined {
  if (!signal.aborted) return undefined
  const cause = signal.reason as AgentCancelCause | undefined
  if (cause === undefined || typeof cause !== 'object') return { kind: 'user' }
  switch (cause.kind) {
    case 'user':
    case 'parent':
    case 'disposed':
      return { kind: cause.kind }
    case 'hook':
      return { kind: 'hook', reason: cause.reason }
    default:
      return { kind: 'user' }
  }
}

function formatToolArgs(update: AcpToolCallUpdate): string {
  const raw = update.rawInput ?? update.args ?? {}
  if (typeof raw === 'string') return raw
  try {
    return JSON.stringify(raw)
  } catch {
    return '{}'
  }
}

function extractToolOutputText(update: AcpToolCallUpdate): string {
  if (Array.isArray(update.content) && update.content.length > 0) {
    const parts: string[] = []
    for (const item of update.content) {
      if (typeof item.content?.text === 'string' && item.content.text.length > 0) {
        parts.push(item.content.text)
      } else if (typeof item.text === 'string' && item.text.length > 0) {
        parts.push(item.text)
      }
    }
    if (parts.length > 0) return parts.join('\n')
  }
  if (update.rawOutput !== undefined) {
    if (typeof update.rawOutput === 'string') return update.rawOutput
    try {
      return JSON.stringify(update.rawOutput, null, 2)
    } catch {
      return String(update.rawOutput)
    }
  }
  return update.status === 'failed' ? 'Tool execution failed.' : 'Completed.'
}

function mapAcpUsage(usage: AcpUsage | undefined): TokenUsage | undefined {
  if (usage === undefined) return undefined
  const inputTokens = usage.inputTokens ?? 0
  const outputTokens = usage.outputTokens ?? 0
  if (inputTokens === 0 && outputTokens === 0 && (usage.totalTokens ?? 0) === 0) return undefined
  return {
    inputTokens,
    outputTokens,
    ...(usage.totalTokens === undefined ? {} : { totalTokens: usage.totalTokens }),
    ...(usage.cachedReadTokens === undefined ? {} : { cacheReadTokens: usage.cachedReadTokens }),
    ...(usage.cachedWriteTokens === undefined ? {} : { cacheWriteTokens: usage.cachedWriteTokens }),
    ...(usage.thoughtTokens === undefined ? {} : { reasoningTokens: usage.thoughtTokens }),
  }
}

function pickPermissionOption(
  options: readonly AcpPermissionOption[] | undefined,
  outcome: ApprovalOutcome,
): AcpPermissionOutcome {
  if (outcome === 'cancelled' || options === undefined || options.length === 0) {
    return { outcome: 'cancelled' }
  }
  if (outcome === 'allowed-once') {
    const match = options.find(opt => opt.kind === 'allow_once')
      ?? options.find(opt => opt.kind === 'allow_always')
      ?? options.find(opt => /allow/i.test(opt.optionId) || /allow/i.test(opt.name ?? ''))
      ?? options[0]
    return match !== undefined
      ? { outcome: 'selected', optionId: match.optionId }
      : { outcome: 'cancelled' }
  }
  const reject = options.find(opt => opt.kind === 'reject_once')
    ?? options.find(opt => opt.kind === 'reject_always')
    ?? options.find(opt => /reject|deny|cancel/i.test(opt.optionId) || /reject|deny/i.test(opt.name ?? ''))
  return reject !== undefined
    ? { outcome: 'selected', optionId: reject.optionId }
    : { outcome: 'cancelled' }
}

function isSubstantiveUpdate(update: AcpSessionUpdate): boolean {
  switch (update.sessionUpdate) {
    case 'agent_thought_chunk':
    case 'agent_message_chunk': {
      const content = update.content as { text?: unknown } | undefined
      return typeof content?.text === 'string' && content.text.length > 0
    }
    case 'tool_call':
    case 'tool_call_update':
      return true
    default:
      return false
  }
}

/**
 * Manages live DSH streaming blocks (`reasoning` / `text` / `tool-call`)
 * within a single step of an `agy acp` turn.
 */
class StepStreamState {
  readonly attempt: AssistantStreamAttempt
  private nextBlockIndex = 0
  private openBlock: { index: number; type: 'text' | 'reasoning'; text: string } | undefined
  private started = false
  private hasEmittedBlocks = false

  constructor(
    sessionId: SessionId,
    attemptNumber: number,
    nextRevision: () => number,
    readonly turn: number,
    readonly step: number,
    emit: (frame: AssistantStreamFrame) => void,
  ) {
    this.attempt = new AssistantStreamAttempt(sessionId, attemptNumber, nextRevision, turn, step, emit)
  }

  get hasContent(): boolean {
    return this.hasEmittedBlocks || this.openBlock !== undefined
  }

  private ensureStarted(): void {
    if (this.started) return
    this.started = true
    this.attempt.start()
  }

  pushText(text: string): void {
    if (text.length === 0 || this.attempt.ended) return
    this.ensureStarted()
    if (this.openBlock !== undefined && this.openBlock.type !== 'text') {
      this.closeOpenBlock()
    }
    if (this.openBlock === undefined) {
      const index = this.nextBlockIndex++
      this.openBlock = { index, type: 'text', text: '' }
      this.attempt.push({ type: 'block-start', index, blockType: 'text' })
    }
    this.openBlock.text += text
    this.attempt.push({ type: 'text-delta', index: this.openBlock.index, text })
  }

  pushReasoning(text: string): void {
    if (text.length === 0 || this.attempt.ended) return
    this.ensureStarted()
    if (this.openBlock !== undefined && this.openBlock.type !== 'reasoning') {
      this.closeOpenBlock()
    }
    if (this.openBlock === undefined) {
      const index = this.nextBlockIndex++
      this.openBlock = { index, type: 'reasoning', text: '' }
      this.attempt.push({ type: 'block-start', index, blockType: 'reasoning' })
    }
    this.openBlock.text += text
    this.attempt.push({ type: 'reasoning-delta', index: this.openBlock.index, text })
  }

  pushToolCall(callId: ToolCallId, name: string, argsJson: string): void {
    if (this.attempt.ended) return
    this.ensureStarted()
    this.closeOpenBlock()
    const index = this.nextBlockIndex++
    this.attempt.push({ type: 'block-start', index, blockType: 'tool-call' })
    this.attempt.push({ type: 'tool-call-delta', index, id: callId, name, argumentsDelta: argsJson })
    this.attempt.push({
      type: 'block-end',
      index,
      block: { type: 'tool-call', id: callId, name, arguments: argsJson },
    })
    this.hasEmittedBlocks = true
  }

  private closeOpenBlock(): void {
    if (this.openBlock === undefined) return
    const { index, type, text } = this.openBlock
    this.openBlock = undefined
    const block: ContentBlock = type === 'text' ? { type: 'text', text } : { type: 'reasoning', text }
    this.attempt.push({ type: 'block-end', index, block })
    this.hasEmittedBlocks = true
  }

  commit(
    session: Session,
    modelId: string,
    finishKind: 'stop' | 'tool-calls' | 'interrupted',
    usage?: TokenUsage,
  ): void {
    if (this.attempt.ended) return
    if (!this.started) return
    this.closeOpenBlock()
    if (usage !== undefined) {
      this.attempt.push({ type: 'usage', usage })
    }
    if (finishKind === 'interrupted') {
      const content = this.attempt.interruptedBlocks()
      if (content.length > 0) {
        this.attempt.settle('assistant/message', () => session.append('assistant/message', {
          turn: this.turn,
          step: this.step,
          message: createAssistantMessage({
            content,
            source: { provider: AGY_PROVIDER_ID, model: modelId },
          }),
          interrupted: true,
          ...(usage === undefined ? {} : { usage }),
          stream: this.attempt.stream,
        }, { surfaceOp: 'append' }).seq)
      } else {
        this.attempt.settle('assistant/attempt', () => session.append('assistant/attempt', {
          turn: this.turn,
          step: this.step,
          stream: this.attempt.stream,
        }).seq)
      }
      return
    }
    this.attempt.push({ type: 'finish', reason: { kind: finishKind } })
    const blocks = this.attempt.blocks()
    if (blocks.length === 0) {
      this.attempt.abandon()
      return
    }
    const message = createAssistantMessage({
      content: blocks,
      source: { provider: AGY_PROVIDER_ID, model: modelId },
    })
    this.attempt.settle('assistant/message', () => session.append('assistant/message', {
      turn: this.turn,
      step: this.step,
      message,
      ...(usage === undefined ? {} : { usage }),
      stream: this.attempt.stream,
    }, { surfaceOp: 'append' }).seq)
  }

  abandon(): void {
    if (this.started && !this.attempt.ended) {
      this.attempt.abandon()
    }
  }
}

interface TrackedToolCall {
  readonly callId: ToolCallId
  readonly name: string
  readonly argsJson: string
  announced: boolean
  settled: boolean
}

/**
 * Deterministic per-turn DSH v4 event & streaming state machine.
 *
 * Enforces all DSH v4 invariants regardless of how `agy acp` interleaves
 * parallel tool calls, background task pauses, or streaming text/thought chunks:
 * 1. `assistant/message` advertising `tool-call` blocks ALWAYS commits BEFORE
 *    matching `tool/call` and `tool/result` events.
 * 2. Once a step's `assistant/message` commits, any new `tool_call`, thought,
 *    or text arriving while sibling tool calls are still in-flight is queued
 *    in `deferredUpdates` until all advertised tools in that step settle and
 *    `step/end` closes — then drained cleanly into `step + 1`.
 * 3. `finish()` / `interrupt()` / `fail()` always settle every advertised tool
 *    call before closing `step/end`.
 */
class TurnStreamController {
  private currentStep: number
  private stepOpen: boolean
  private streamState: StepStreamState | undefined
  private readonly stepCalls = new Map<string, TrackedToolCall>()
  private readonly deferredUpdates: AcpSessionUpdate[] = []

  constructor(
    private readonly session: Session,
    private readonly turn: number,
    private readonly modelId: string,
    private readonly nextAttempt: () => number,
    private readonly nextRevision: () => number,
    private readonly emitFrame: (frame: AssistantStreamFrame) => void,
    private readonly onStepChanged: (step: number) => void,
    initialStep = 0,
  ) {
    this.currentStep = initialStep
    this.stepOpen = initialStep > 0
    if (this.stepOpen) {
      this.streamState = this.createStream(initialStep)
    }
  }

  get hasPendingTools(): boolean {
    for (const entry of this.stepCalls.values()) {
      if (!entry.settled) return true
    }
    return false
  }

  private createStream(step: number): StepStreamState {
    return new StepStreamState(
      this.session.id,
      this.nextAttempt(),
      this.nextRevision,
      this.turn,
      step,
      this.emitFrame,
    )
  }

  private ensureStepOpen(): void {
    if (this.stepOpen) return
    this.currentStep += 1
    this.onStepChanged(this.currentStep)
    this.session.append('step/start', { turn: this.turn, step: this.currentStep })
    this.stepOpen = true
    this.stepCalls.clear()
    this.streamState = this.createStream(this.currentStep)
  }

  private closeStep(): void {
    if (!this.stepOpen) return
    this.stepOpen = false
    this.stepCalls.clear()
    this.streamState = undefined
    this.session.append('step/end', { turn: this.turn, step: this.currentStep })
  }

  private resolveUnsettledStepCalls(reasonText: string): void {
    for (const entry of this.stepCalls.values()) {
      if (entry.settled) continue
      if (!entry.announced) {
        entry.announced = true
        this.session.append('tool/call', {
          turn: this.turn,
          step: this.currentStep,
          callId: entry.callId,
          name: entry.name,
          arguments: entry.argsJson,
        })
      }
      entry.settled = true
      this.session.append('tool/result', {
        turn: this.turn,
        step: this.currentStep,
        message: createToolResultMessage({
          callId: entry.callId,
          content: [{ type: 'text', text: reasonText }],
          isError: true,
        }),
      }, { surfaceOp: 'append' })
    }
  }

  private drainDeferred(): void {
    if (this.deferredUpdates.length === 0) return
    const batch = this.deferredUpdates.splice(0, this.deferredUpdates.length)
    for (const queued of batch) {
      this.handleUpdate(queued)
    }
  }

  handleUpdate(update: AcpSessionUpdate): void {
    switch (update.sessionUpdate) {
      case 'agent_thought_chunk':
      case 'agent_message_chunk': {
        const content = update.content as { text?: unknown } | undefined
        const text = typeof content?.text === 'string' ? content.text : undefined
        if (text === undefined || text.length === 0) return

        // If this step already committed its assistant/message (waiting on tool results), defer until step closes.
        if (this.stepOpen && this.streamState?.attempt.ended) {
          if (this.hasPendingTools) {
            this.deferredUpdates.push(update)
            return
          }
          this.closeStep()
        }
        this.ensureStepOpen()
        if (update.sessionUpdate === 'agent_thought_chunk') {
          this.streamState?.pushReasoning(text)
        } else {
          this.streamState?.pushText(text)
        }
        break
      }

      case 'tool_call': {
        const tc = update as AcpToolCallUpdate
        // If this step's assistant/message already committed, defer new tool calls to the next step.
        if (this.stepOpen && this.streamState?.attempt.ended) {
          if (this.stepCalls.has(tc.toolCallId)) {
            // Update for an already-tracked call in this step; handle below if completed.
            if (tc.status === 'completed' || tc.status === 'failed') {
              this.settleToolCall(tc)
            }
            return
          }
          if (this.hasPendingTools) {
            this.deferredUpdates.push(update)
            return
          }
          this.closeStep()
        }
        this.ensureStepOpen()
        const callId = brandString<ToolCallId>(tc.toolCallId)
        const toolName = tc.name ?? tc.title ?? 'tool'
        const argsJson = formatToolArgs(tc)
        if (!this.stepCalls.has(tc.toolCallId)) {
          this.stepCalls.set(tc.toolCallId, {
            callId,
            name: toolName,
            argsJson,
            announced: false,
            settled: false,
          })
          this.streamState?.pushToolCall(callId, toolName, argsJson)
        }
        if (tc.status === 'completed' || tc.status === 'failed') {
          this.settleToolCall(tc)
        }
        break
      }

      case 'tool_call_update': {
        const tc = update as AcpToolCallUpdate
        if (tc.status !== 'completed' && tc.status !== 'failed') return
        if (!this.stepCalls.has(tc.toolCallId)) {
          // Completion arrived for a call that was deferred or never sent an initial `tool_call`.
          if (this.stepOpen && this.streamState?.attempt.ended && this.hasPendingTools) {
            this.deferredUpdates.push(update)
            return
          }
          if (this.stepOpen && this.streamState?.attempt.ended) {
            this.closeStep()
          }
          this.ensureStepOpen()
          const callId = brandString<ToolCallId>(tc.toolCallId)
          const toolName = tc.name ?? tc.title ?? 'tool'
          const argsJson = formatToolArgs(tc)
          this.stepCalls.set(tc.toolCallId, {
            callId,
            name: toolName,
            argsJson,
            announced: false,
            settled: false,
          })
          this.streamState?.pushToolCall(callId, toolName, argsJson)
        }
        this.settleToolCall(tc)
        break
      }

      default:
        break
    }
  }

  private settleToolCall(tc: AcpToolCallUpdate): void {
    const info = this.stepCalls.get(tc.toolCallId)
    if (info === undefined || info.settled) return

    // V4 format invariant: assistant/message advertising tool-call blocks commits BEFORE tool/call & tool/result.
    if (this.streamState !== undefined && !this.streamState.attempt.ended && this.streamState.hasContent) {
      this.streamState.commit(this.session, this.modelId, 'tool-calls')
    }

    if (!info.announced) {
      info.announced = true
      this.session.append('tool/call', {
        turn: this.turn,
        step: this.currentStep,
        callId: info.callId,
        name: info.name,
        arguments: info.argsJson,
      })
    }

    info.settled = true
    const isError = tc.status === 'failed'
    const outputText = extractToolOutputText(tc)
    this.session.append('tool/result', {
      turn: this.turn,
      step: this.currentStep,
      message: createToolResultMessage({
        callId: info.callId,
        content: [{ type: 'text', text: outputText }],
        isError,
      }),
    }, { surfaceOp: 'append' })

    if (!this.hasPendingTools) {
      this.closeStep()
      this.drainDeferred()
    }
  }

  finish(usage?: TokenUsage): void {
    // If any tools were advertised without explicit completion before turn end, settle them cleanly.
    if (this.stepOpen) {
      const hasUnsettled = this.hasPendingTools
      if (this.streamState !== undefined && !this.streamState.attempt.ended) {
        this.streamState.commit(this.session, this.modelId, hasUnsettled ? 'tool-calls' : 'stop', usage)
      }
      if (hasUnsettled) {
        this.resolveUnsettledStepCalls('Tool call finished without explicit output.')
      }
      this.closeStep()
    }
    if (this.deferredUpdates.length > 0) {
      this.drainDeferred()
      this.finish(usage)
    }
  }

  interrupt(reasonText: string): void {
    this.deferredUpdates.length = 0
    if (!this.stepOpen) return
    if (this.streamState !== undefined && !this.streamState.attempt.ended) {
      try {
        this.streamState.commit(this.session, this.modelId, 'interrupted')
      } catch {
        this.streamState.abandon()
      }
    } else if (this.hasPendingTools) {
      this.resolveUnsettledStepCalls(reasonText)
    }
    this.closeStep()
  }

  fail(reasonText: string): void {
    this.deferredUpdates.length = 0
    if (!this.stepOpen) return
    if (this.streamState !== undefined && !this.streamState.attempt.ended) {
      this.streamState.abandon()
    } else if (this.hasPendingTools) {
      this.resolveUnsettledStepCalls(reasonText)
    }
    this.closeStep()
  }
}

interface BackgroundTurnState {
  readonly turn: number
  readonly controller: TurnStreamController
  quiescenceTimer: ReturnType<typeof setTimeout> | undefined
}

export class AgyAcpAgent implements Agent, LiveSessionIngestor {
  readonly model: AgentModel
  readonly inbox: AgyInbox
  readonly scope: Scope
  readonly ctx: Context

  private phase: Phase
  private activityDone: Promise<void> = Promise.resolve()
  private readonly dispatch: AgentEventDispatch
  private assistantStreamRevision = 0
  private assistantAttemptCounter = 0

  private agySessionId: string | undefined
  private activeModelId: string | undefined
  private lastKnownTitle: string | undefined
  private pendingForkPreamble: string | undefined

  private boundAcpSessionId: string | undefined
  private unsubscribeAcpUpdates: (() => void) | undefined
  private unsubscribeAcpPermissions: (() => void) | undefined

  /** Active foreground `session/prompt` turn stream controller & signal. */
  private activeTurn: { readonly controller: TurnStreamController; readonly signal: AbortSignal } | undefined
  /** Synthetic turn capturing unsolicited post-turn background task / timer wakeups. */
  private backgroundTurn: BackgroundTurnState | undefined

  constructor(
    private readonly hostCtx: Context,
    public readonly id: SessionId,
    public readonly options: AgentOptions,
    public readonly session: Session,
    projections: AgyAgentProjections,
    lastTurn: number,
    private readonly lifetimeSignal: AbortSignal,
    private readonly deps: AgyAgentDeps,
  ) {
    this.dispatch = agentEvents(hostCtx, this)
    this.scope = createScope(hostCtx, this)
    this.ctx = this.scope.ctx
    this.model = new AgentModel(projections.modelSelection, session, options)
    this.inbox = new AgyInbox(projections.inbox, session, this.dispatch)
    this.phase = { kind: 'idle', lastTurn }

    const existingBinding = deps.bindings.get(id)
    if (existingBinding !== undefined) {
      this.agySessionId = existingBinding.agySessionId
    } else if (deps.forkPlan?.mode === 'seed-replay' && deps.forkPlan.preamble.length > 0) {
      this.pendingForkPreamble = deps.forkPlan.preamble
    } else if (session.header.isSeeded) {
      // Resumed a mid-conversation fork before its first prompt: reconstruct forked prefix from the stored seed.
      const preamble = formatForkSeedContext(session.snapshotEvents(), session.inheritedEventCount)
      if (preamble.length > 0) {
        this.pendingForkPreamble = preamble
      }
    }
  }

  get status(): AgentStatus {
    return this.phase.kind === 'running' || this.backgroundTurn !== undefined ? 'running' : 'idle'
  }

  /** Clean up persistent ACP listeners & any open background turn on agent disposal. */
  disposeAcpListeners(): void {
    this.closeBackgroundTurn({ kind: 'aborted', reason: { kind: 'disposed' } })
    this.unsubscribeAcpUpdates?.()
    this.unsubscribeAcpUpdates = undefined
    this.unsubscribeAcpPermissions?.()
    this.unsubscribeAcpPermissions = undefined
    this.boundAcpSessionId = undefined
  }

  /**
   * Append externally produced `agy` updates (e.g. from `agy` CLI/IDE or
   * external background tasks) directly onto this live idle DSH session so
   * open browser tabs stream them immediately over SSE without reload.
   */
  async ingestExternalUpdates(
    updates: readonly AcpSessionUpdate[],
    modelId: string,
    title?: string,
  ): Promise<boolean> {
    if (this.phase.kind !== 'idle' || this.backgroundTurn !== undefined) {
      return false
    }
    return await this.runMaintenance(async () => {
      const changed = appendUpdatesToSession(this.session, updates, modelId, title)
      if (changed) {
        const boundary = this.hostCtx.agents.turnBoundaryOf(this.session)
        if (this.phase.kind === 'maintenance') {
          this.phase.lastTurn = Math.max(this.phase.lastTurn, boundary.lastTurn)
        }
      }
      return changed
    })
  }

  private setPhase(next: Phase): void {
    const previousStatus = this.status
    this.phase = next
    const status = this.status
    if (status !== previousStatus) {
      this.dispatch.emit('agent/status', { status })
    }
  }

  send(message: UserMessage, target: InboxTarget, wakeup: boolean): void {
    const wakingAfterAbort = wakeup && this.phase.kind !== 'idle' && this.phase.abort.signal.aborted
    const resolvedTarget = wakingAfterAbort ? 'next-turn' : target
    this.inbox.splice(resolvedTarget, Infinity, 0, [message])
    if (wakeup) this.wakeDriver(wakingAfterAbort)
  }

  followup(input: UserMessage): void {
    this.send(input, 'next-turn', true)
  }

  steer(input: UserMessage): void {
    this.send(input, 'next-step', true)
  }

  inject(input: UserMessage): void {
    this.send(input, 'next-step', false)
  }

  cancel(cause: AgentCancelCause, options: CancelOptions = {}): void {
    try {
      if (!options.keepInbox) this.inbox.clear()
    } finally {
      if (this.backgroundTurn !== undefined) {
        this.closeBackgroundTurn({ kind: 'aborted', reason: cause })
      }
      if (this.phase.kind !== 'idle') {
        if (!options.keepInbox) this.phase.wakeRequested = false
        this.phase.abort.abort(cause)
      }
      if (this.agySessionId !== undefined) {
        this.deps.client.cancel(this.agySessionId)
      }
    }
  }

  runMaintenance<T>(job: (signal: AbortSignal) => Promise<T>): Promise<T> {
    if (this.phase.kind !== 'idle') throw new Error(`agent "${this.id}" already has active work`)
    this.closeBackgroundTurn({ kind: 'completed' })
    const done = Promise.withResolvers<void>()
    const maintenance: Phase = {
      kind: 'maintenance',
      abort: new AbortController(),
      lastTurn: this.phase.lastTurn,
      wakeRequested: false,
    }
    this.setPhase(maintenance)
    this.activityDone = done.promise
    return (async () => {
      try {
        return await job(maintenance.abort.signal)
      } finally {
        this.setPhase({ kind: 'idle', lastTurn: maintenance.lastTurn })
        const cause = abortedCancelCause(maintenance.abort.signal)
        if (cause?.kind !== 'disposed' && maintenance.wakeRequested && this.inbox.hasPending) this.wakeDriver()
        done.resolve()
      }
    })()
  }

  async whenIdle(): Promise<void> {
    let activity: Promise<void>
    do {
      await (activity = this.activityDone)
    } while (activity !== this.activityDone)
  }

  private wakeDriver(wakeAfterAbort = false): void {
    if (this.lifetimeSignal.aborted) return
    if (this.phase.kind !== 'idle') {
      const reason = abortedCancelCause(this.phase.abort.signal)
      if (reason?.kind !== 'disposed' && (this.phase.kind === 'maintenance' || wakeAfterAbort)) {
        this.phase.wakeRequested = true
      }
      return
    }
    // Close any open background wakeup turn cleanly before starting the user's turn.
    this.closeBackgroundTurn({ kind: 'completed' })

    const driver = Promise.withResolvers<void>()
    this.activityDone = driver.promise
    this.setPhase({
      kind: 'running',
      abort: new AbortController(),
      turn: this.phase.lastTurn,
      step: 0,
      wakeRequested: false,
    })
    this.hostCtx.agents.withInitiator(this, () => this.kick()).then(driver.resolve, driver.reject)
  }

  private throwError(error: unknown): never {
    const turn = this.phase.kind === 'running' ? this.phase.turn : this.phase.lastTurn
    const step = this.phase.kind === 'running' ? this.phase.step : 0
    this.dispatch.emit('agent/error', { turn, step, error })
    throw error
  }

  private async kick(): Promise<void> {
    try {
      while (await this.runTurn()) {}
    } catch {
      // Errors and cancellation are reported and recorded at the turn boundary.
    } finally {
      if (this.phase.kind === 'running') {
        const { turn, wakeRequested } = this.phase
        this.setPhase({ kind: 'idle', lastTurn: turn })
        if (wakeRequested && this.inbox.hasPending) this.wakeDriver()
      }
    }
  }

  /** Attach session-lifetime persistent ACP update and permission listeners. */
  private bindAcpListeners(agySessionId: string): void {
    if (this.boundAcpSessionId === agySessionId) return
    this.unsubscribeAcpUpdates?.()
    this.unsubscribeAcpPermissions?.()
    this.boundAcpSessionId = agySessionId

    this.unsubscribeAcpPermissions = this.deps.client.setPermissionHandler(
      agySessionId,
      params => this.handlePermissionRequest(params),
    )

    this.unsubscribeAcpUpdates = this.deps.client.onSessionUpdate(agySessionId, (update: AcpSessionUpdate) => {
      this.handleIncomingAcpUpdate(update)
    })
  }

  private handleIncomingAcpUpdate(update: AcpSessionUpdate): void {
    if (this.lifetimeSignal.aborted) return

    // Always handle metadata updates regardless of phase.
    if (update.sessionUpdate === 'session_info_update') {
      const title = typeof update.title === 'string' ? update.title : undefined
      this.maybeUpdateTitle(title)
      return
    }
    if (update.sessionUpdate === 'usage_update') {
      if (typeof update.size === 'number' && update.size > 0) {
        this.deps.llmAdapter.updateContextWindow(update.size)
      }
      return
    }

    // Active foreground turn receives updates directly.
    if (this.activeTurn !== undefined) {
      if (!this.activeTurn.signal.aborted) {
        this.activeTurn.controller.handleUpdate(update)
      }
      return
    }

    // Idle unsolicited update (e.g. background task / subagent / scheduled wakeup).
    if (this.phase.kind === 'idle' && isSubstantiveUpdate(update)) {
      this.handleUnsolicitedBackgroundUpdate(update)
    }
  }

  private handleUnsolicitedBackgroundUpdate(update: AcpSessionUpdate): void {
    if (this.phase.kind !== 'idle') return
    if (this.backgroundTurn === undefined) {
      const previousStatus = this.status
      const turn = this.phase.lastTurn + 1
      this.session.append('turn/start', { turn })
      this.phase.lastTurn = turn
      const modelId = this.activeModelId ?? this.model.current()?.model ?? this.deps.llmAdapter.getDefaultModelId()
      const controller = new TurnStreamController(
        this.session,
        turn,
        modelId,
        () => ++this.assistantAttemptCounter,
        () => ++this.assistantStreamRevision,
        (frame) => { this.dispatch.emit('agent/assistant-stream', { frame }) },
        () => {},
      )
      this.backgroundTurn = { turn, controller, quiescenceTimer: undefined }
      if (this.status !== previousStatus) {
        this.dispatch.emit('agent/status', { status: this.status })
      }
    }

    this.backgroundTurn.controller.handleUpdate(update)
    this.scheduleBackgroundQuiescence()
  }

  private scheduleBackgroundQuiescence(): void {
    const bg = this.backgroundTurn
    if (bg === undefined) return
    if (bg.quiescenceTimer !== undefined) {
      clearTimeout(bg.quiescenceTimer)
      bg.quiescenceTimer = undefined
    }
    if (bg.controller.hasPendingTools) return
    bg.quiescenceTimer = setTimeout(() => {
      if (this.backgroundTurn === bg && !bg.controller.hasPendingTools) {
        this.closeBackgroundTurn({ kind: 'completed' })
      }
    }, BACKGROUND_QUIESCENCE_MS)
    bg.quiescenceTimer.unref()
  }

  private closeBackgroundTurn(reason: TurnEndReason): void {
    const bg = this.backgroundTurn
    if (bg === undefined) return
    if (bg.quiescenceTimer !== undefined) {
      clearTimeout(bg.quiescenceTimer)
      bg.quiescenceTimer = undefined
    }
    const previousStatus = this.status
    this.backgroundTurn = undefined
    try {
      if (reason.kind === 'completed') {
        bg.controller.finish()
      } else {
        bg.controller.interrupt('Background turn interrupted.')
      }
      this.session.append('turn/end', { turn: bg.turn, reason })
      this.touchBindingTimestamp()
    } catch (error: unknown) {
      this.hostCtx.logger.warn(`[agy-acp] failed to close background turn for "${this.id}": ${errorChain(error)}`)
    } finally {
      if (this.status !== previousStatus) {
        this.dispatch.emit('agent/status', { status: this.status })
      }
    }
  }

  private touchBindingTimestamp(): void {
    if (this.agySessionId === undefined) return
    const firstUserMsgId = extractFirstUserMsgId(this.session.snapshotEvents())
    this.deps.bindings.set(this.id, {
      agySessionId: this.agySessionId,
      cwd: this.session.header.cwd ?? process.cwd(),
      updatedAt: Date.now(),
      ...(firstUserMsgId === undefined ? {} : { firstUserMsgId }),
    })
  }

  private async ensureAcpSession(signal: AbortSignal): Promise<string> {
    const cwd = this.session.header.cwd ?? process.cwd()
    if (this.agySessionId !== undefined) {
      try {
        const resumed = await this.deps.client.resumeSession(this.agySessionId, cwd, [])
        signal.throwIfAborted()
        this.agySessionId = resumed.sessionId
        if (resumed.models?.availableModels !== undefined) {
          this.deps.onModelsDiscovered(resumed.models.availableModels, resumed.models.currentModelId)
        }
        if (resumed.models?.currentModelId !== undefined) {
          this.activeModelId = resumed.models.currentModelId
        }
        this.bindAcpListeners(this.agySessionId)
        return this.agySessionId
      } catch (error: unknown) {
        if (signal.aborted) throw error
        this.hostCtx.logger.warn(
          `[agy-acp] failed to resume ACP session "${this.agySessionId}", creating a fresh ACP session: ${errorChain(error)}`,
        )
        this.agySessionId = undefined
      }
    }

    // If this is a native full-tail fork whose ACP fork was deferred, fork now.
    if (this.deps.forkPlan?.mode === 'native') {
      try {
        const forked = await this.deps.client.forkSession(this.deps.forkPlan.parentAgySessionId, cwd, [])
        signal.throwIfAborted()
        this.agySessionId = forked.sessionId
        this.pendingForkPreamble = undefined
        this.touchBindingTimestamp()
        if (forked.models?.availableModels !== undefined) {
          this.deps.onModelsDiscovered(forked.models.availableModels, forked.models.currentModelId)
        }
        if (forked.models?.currentModelId !== undefined) {
          this.activeModelId = forked.models.currentModelId
        }
        this.bindAcpListeners(forked.sessionId)
        return forked.sessionId
      } catch (error: unknown) {
        if (signal.aborted) throw error
        this.hostCtx.logger.warn(
          `[agy-acp] native session/fork failed, falling back to seeded session/new: ${errorChain(error)}`,
        )
        if (this.deps.forkPlan.fallbackPreamble.length > 0) {
          this.pendingForkPreamble = this.deps.forkPlan.fallbackPreamble
        }
      }
    }

    const created = await this.deps.client.newSession(cwd, [])
    signal.throwIfAborted()
    this.agySessionId = created.sessionId
    this.touchBindingTimestamp()
    if (created.models?.availableModels !== undefined) {
      this.deps.onModelsDiscovered(created.models.availableModels, created.models.currentModelId)
    }
    if (created.models?.currentModelId !== undefined) {
      this.activeModelId = created.models.currentModelId
    }
    this.bindAcpListeners(created.sessionId)
    return created.sessionId
  }

  private async syncSelectedModel(agySessionId: string): Promise<string> {
    const desired = this.model.current()?.model ?? this.deps.llmAdapter.getDefaultModelId()
    if (desired.length > 0 && desired !== this.activeModelId) {
      try {
        await this.deps.client.setModel(agySessionId, desired)
        this.activeModelId = desired
      } catch (error: unknown) {
        this.hostCtx.logger.warn(`[agy-acp] failed to switch model to "${desired}": ${errorChain(error)}`)
      }
    }
    const effective = this.activeModelId ?? desired
    const previous = this.session.requestContext()
    if (previous?.provider !== AGY_PROVIDER_ID || previous.model !== effective) {
      this.session.append('request/context', {
        provider: AGY_PROVIDER_ID,
        model: effective,
        contextWindow: 1_048_576,
      })
    }
    return effective
  }

  private async buildAcpPrompt(messages: readonly UserMessage[]): Promise<AcpPromptContentBlock[]> {
    const blocks: AcpPromptContentBlock[] = []
    const attachments = this.hostCtx.get('attachments')
    for (const message of messages) {
      for (const part of message.content) {
        if (part.type === 'text') {
          if (part.text.length > 0) blocks.push({ type: 'text', text: part.text })
        } else if (part.type === 'image' && attachments !== undefined) {
          try {
            const stored = await attachments.readImage(part.attachment)
            blocks.push({
              type: 'image',
              data: Buffer.from(stored.data).toString('base64'),
              mimeType: part.attachment.mediaType,
            })
          } catch (error: unknown) {
            this.hostCtx.logger.warn(`[agy-acp] could not read image attachment: ${errorChain(error)}`)
          }
        } else if (part.type === 'file') {
          blocks.push({ type: 'text', text: fileHandleText(part.attachment, attachments?.fileHostPath(part.attachment)) })
        }
      }
    }
    return blocks
  }

  private maybeUpdateTitle(title: string | undefined): void {
    if (title === undefined) return
    const normalized = truncateTitleUtf8(title.replace(/\s+/g, ' ').trim(), 80)
    if (normalized.length === 0 || normalized === this.lastKnownTitle) return
    this.lastKnownTitle = normalized
    try {
      const events = this.session.snapshotEvents()
      let firstHumanUserSeq: SessionSeq | undefined
      for (const event of events) {
        if (event.type === 'user/message' && event.data.source.kind === 'user') {
          firstHumanUserSeq = event.seq
          break
        }
      }
      if (firstHumanUserSeq === undefined) return
      for (let i = events.length - 1; i >= 0; i -= 1) {
        const event = events[i]
        if (event.type === 'session/title') {
          if (event.data.source.kind === 'user') return
          if (event.data.title === normalized) return
          break
        }
      }
      this.session.append('session/title', {
        title: normalized,
        messageSeqs: [firstHumanUserSeq],
        source: { kind: 'provider', provider: SessionTitleProviderId('antigravity') },
      })
    } catch {
      // Best-effort title sync.
    }
  }

  private async handlePermissionRequest(params: AcpPermissionRequestParams): Promise<AcpPermissionOutcome> {
    const approval = this.hostCtx.get('approval')
    if (approval === undefined) {
      return { outcome: 'cancelled' }
    }
    const signal = this.activeTurn?.signal ?? this.lifetimeSignal
    const toolName = params.toolCall?.name ?? params.toolCall?.title ?? 'agy_tool'
    const callId = params.toolCall?.toolCallId !== undefined
      ? brandString<ToolCallId>(params.toolCall.toolCallId)
      : undefined
    const reason = params.toolCall?.title !== undefined && params.toolCall.title !== toolName
      ? params.toolCall.title
      : undefined
    const outcome = await approval.request({
      agent: this,
      toolName,
      ...(callId === undefined ? {} : { callId }),
      ...(reason === undefined ? {} : { reason }),
      signal,
    })
    return pickPermissionOption(params.options, outcome)
  }

  private async runTurn(): Promise<boolean> {
    if (this.phase.kind !== 'running') {
      this.throwError(new Error(`agent "${this.id}": turn without driver reservation`))
    }
    const phase = this.phase
    const { signal } = phase.abort
    signal.throwIfAborted()

    const turn = phase.turn + 1
    try {
      this.session.append('turn/start', { turn })
    } catch (error: unknown) {
      this.throwError(error)
    }
    phase.turn = turn

    let turnEnds: TurnEndReason = { kind: 'completed' }
    let controller: TurnStreamController | undefined

    try {
      const claimed = this.inbox.claim('next-turn', turn)
      if (claimed.length === 0) {
        turnEnds = { kind: 'completed' }
        return false
      }

      phase.step = 1
      this.session.append('step/start', { turn, step: 1 })
      for (const message of claimed) {
        this.session.append('user/message', message, { surfaceOp: 'append' })
      }
      signal.throwIfAborted()

      const promptBlocks = await this.buildAcpPrompt(claimed)
      signal.throwIfAborted()
      if (promptBlocks.length === 0) {
        this.session.append('step/end', { turn, step: 1 })
        turnEnds = { kind: 'completed' }
        return false
      }

      const agySessionId = await this.ensureAcpSession(signal)
      const modelId = await this.syncSelectedModel(agySessionId)
      signal.throwIfAborted()

      const outboundBlocks: AcpPromptContentBlock[] = this.pendingForkPreamble !== undefined
        ? [{ type: 'text', text: this.pendingForkPreamble }, ...promptBlocks]
        : promptBlocks
      const consumedForkPreamble = this.pendingForkPreamble !== undefined

      controller = new TurnStreamController(
        this.session,
        turn,
        modelId,
        () => ++this.assistantAttemptCounter,
        () => ++this.assistantStreamRevision,
        (frame) => { this.dispatch.emit('agent/assistant-stream', { frame }) },
        (step) => { phase.step = step },
        1,
      )
      this.activeTurn = { controller, signal }

      const result = await this.deps.client.prompt(agySessionId, outboundBlocks, signal)
      signal.throwIfAborted()
      if (consumedForkPreamble) {
        this.pendingForkPreamble = undefined
      }

      controller.finish(mapAcpUsage(result.usage))
      turnEnds = result.stopReason === 'max_tokens' ? { kind: 'max-tokens' } : { kind: 'completed' }
      this.touchBindingTimestamp()
    } catch (error: unknown) {
      const cause = abortedCancelCause(signal)
      if (cause !== undefined) {
        if (controller !== undefined) {
          controller.interrupt('Cancelled.')
        } else if (phase.step === 1) {
          this.session.append('step/end', { turn, step: 1 })
        }
        turnEnds = { kind: 'aborted', reason: cause }
        try {
          this.inbox.returnClaims()
        } catch (returnError: unknown) {
          this.throwError(returnError)
        }
        throw error
      }
      if (controller !== undefined) {
        controller.fail('Aborted due to error.')
      } else if (phase.step === 1) {
        this.session.append('step/end', { turn, step: 1 })
      }
      turnEnds = {
        kind: 'error',
        error: { message: errorChain(error), code: 'UNKNOWN' },
      }
      try {
        this.inbox.returnClaims()
      } catch (returnError: unknown) {
        this.throwError(returnError)
      }
      this.throwError(error)
    } finally {
      this.activeTurn = undefined
      try {
        this.session.append('turn/end', { turn, reason: turnEnds })
      } catch (error: unknown) {
        this.throwError(error)
      }
    }

    if (!this.inbox.hasPending) return false
    phase.abort = new AbortController()
    phase.wakeRequested = false
    phase.step = 0
    return true
  }
}
