/**
 * Unified, append-only synchronization between Google Antigravity (`agy acp`)
 * conversations and DeepSeek Harness sessions.
 *
 * Key guarantees:
 * - Strictly append-only: never deletes or rewrites existing `.v4.jsonl.zstd`
 *   logs. New turns or background-task continuations are folded cleanly onto
 *   either cold persisted sessions OR live idle sessions in DSH (streaming live
 *   to open browser tabs over SSE without refreshing!).
 * - Content-addressed deduplication: matches the already-recorded prefix in
 *   DSH's `Session` log (user messages, tool call IDs, assistant replies), so
 *   re-syncs are 100% idempotent even when turns alternate between DSH Web and
 *   external `agy` CLI/IDE or background tasks.
 * - Instant sidebar titles: always warms `SessionProjectionCache` immediately
 *   after creating or updating a cold session.
 */

import { existsSync, readdirSync, statSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { homedir } from 'node:os'
import { join } from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import { brandString } from '@deepseek-ai/dsh-brand'
import {
  createAssistantMessage,
  createToolResultMessage,
  createUserMessage,
  errorChain,
  type AssistantStreamRecord,
  type ContentBlock,
  type ToolCallId,
} from '@deepseek-ai/dsh-llm'
import {
  interruptedTurnClosers,
  SESSION_FORMAT_VERSION,
  Session,
  SessionLogOffset,
  type SessionEvent,
  type SessionId,
  type SessionSeq,
} from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-session-projection-cache'
import { SessionTitleProviderId, truncateTitleUtf8 } from '@deepseek-ai/dsh-session-title'
import type {} from '@deepseek-ai/dsh-workspace'
import type {
  AcpListedSession,
  AcpModelInfo,
  AcpSessionUpdate,
  AcpToolCallUpdate,
  AgyAcpClient,
} from './acp-client.js'
import { AGY_PROVIDER_ID } from './agy-llm-adapter.js'
import type { SessionBindingStore } from './bindings.js'
import { extractFirstUserMsgId } from './fork.js'

export interface LiveSessionIngestor {
  readonly hasActiveAcpStream: boolean
  ingestExternalUpdates(
    updates: readonly AcpSessionUpdate[],
    modelId: string,
    title?: string,
  ): Promise<boolean>
}

export interface AgySyncTracker {
  lastSummariesSig?: string
  readonly emptyDiskSigs: Map<string, string>
}

export function createAgySyncTracker(): AgySyncTracker {
  return { emptyDiskSigs: new Map() }
}

export function defaultAgyDataDir(): string {
  return process.env.AGY_DATA_DIR ?? join(homedir(), '.gemini', 'antigravity-cli')
}

function statFilePairSignature(mainPath: string, walPath: string): string | undefined {
  let mainMtime = 0
  let mainSize = 0
  let found = false
  try {
    const st = statSync(mainPath)
    mainMtime = st.mtimeMs
    mainSize = st.size
    found = true
  } catch {
    // Missing main file.
  }
  let walMtime = 0
  let walSize = 0
  try {
    const st = statSync(walPath)
    walMtime = st.mtimeMs
    walSize = st.size
    found = true
  } catch {
    // No active WAL file.
  }
  if (!found) return undefined
  return `${Math.trunc(Math.max(mainMtime, walMtime))}:${mainSize + walSize}`
}

/** Return the current mtime/size signature of an `agy` conversation's SQLite files on disk. */
export function getConversationDiskSig(agySessionId: string, agyDataDir = defaultAgyDataDir()): string | undefined {
  const base = join(agyDataDir, 'conversations', `${agySessionId}.db`)
  return statFilePairSignature(base, `${base}-wal`)
}

interface DiskSnapshot {
  readonly conversations: Map<string, string>
  readonly summariesSig: string | undefined
}

function scanAgyDiskSnapshot(agyDataDir: string): DiskSnapshot | undefined {
  const convDir = join(agyDataDir, 'conversations')
  if (!existsSync(convDir)) return undefined

  const conversations = new Map<string, string>()
  try {
    const entries = readdirSync(convDir)
    for (const name of entries) {
      if (!name.endsWith('.db')) continue
      const sessionId = name.slice(0, -3)
      if (sessionId.length === 0) continue
      const fullPath = join(convDir, name)
      const sig = statFilePairSignature(fullPath, `${fullPath}-wal`)
      if (sig !== undefined) {
        conversations.set(sessionId, sig)
      }
    }
  } catch {
    return undefined
  }

  const summariesBase = join(agyDataDir, 'conversation_summaries.db')
  const summariesSig = statFilePairSignature(summariesBase, `${summariesBase}-wal`)
  return { conversations, summariesSig }
}

export interface HistorySyncOptions {
  /** Shared ACP client (used when `createSyncClient` is not provided). */
  readonly client?: AgyAcpClient
  /**
   * Factory creating a fresh short-lived `AgyAcpClient` per sync batch.
   *
   * `agy acp` caches conversation summaries and loaded cascades in memory for
   * the lifetime of the process and never reloads external writes from SQLite.
   * Using an ephemeral client (spawned only when disk files actually change)
   * guarantees 100% fresh reads, zero stale cache, zero idle CPU, and zero
   * interference with interactive sessions.
   */
  readonly createSyncClient?: () => AgyAcpClient
  /** Path to Antigravity's data directory containing `conversations/*.db`. */
  readonly agyDataDir?: string
  /** Persistent in-memory tracker across periodic sync ticks. */
  readonly tracker?: AgySyncTracker
  /** Force a full sync scan even when no disk changes were detected (e.g. startup). */
  readonly forceFullScan?: boolean
  readonly bindings: SessionBindingStore
  readonly limit: number
  /** When true (startup), fall back to briefly resuming one idle session to discover models if all sessions were up-to-date. */
  readonly discoverModels?: boolean
  readonly getLiveIngestor?: (sessionId: SessionId) => LiveSessionIngestor | undefined
  readonly onModelsDiscovered: (models: readonly AcpModelInfo[], currentModelId?: string) => void
}

export interface HistorySyncResult {
  readonly listed: number
  readonly imported: number
  readonly refreshed: number
  readonly skipped: number
  readonly modelsDiscovered: boolean
}

function hashText(text: string): string {
  return createHash('sha256').update(text.trim()).digest('hex').slice(0, 16)
}

function formatArgs(update: AcpToolCallUpdate): string {
  const raw = update.rawInput ?? update.args ?? {}
  if (typeof raw === 'string') return raw
  try {
    return JSON.stringify(raw)
  } catch {
    return '{}'
  }
}

function extractOutput(update: AcpToolCallUpdate): string {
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

function synthesizeStream(blocks: readonly ContentBlock[], finishKind: 'stop' | 'tool-calls'): AssistantStreamRecord[] {
  const now = Date.now()
  const records: AssistantStreamRecord[] = []
  blocks.forEach((block, index) => {
    records.push({ type: 'chunk', time: now, chunk: { type: 'block-start', index, blockType: block.type } })
    if (block.type === 'text') {
      records.push({ type: 'chunk', time: now, chunk: { type: 'text-delta', index, text: block.text } })
    } else if (block.type === 'reasoning') {
      records.push({ type: 'chunk', time: now, chunk: { type: 'reasoning-delta', index, text: block.text } })
    } else if (block.type === 'tool-call') {
      records.push({
        type: 'chunk',
        time: now,
        chunk: { type: 'tool-call-delta', index, id: block.id, name: block.name, argumentsDelta: block.arguments },
      })
    }
    records.push({ type: 'chunk', time: now, chunk: { type: 'block-end', index, block } })
  })
  records.push({ type: 'chunk', time: now, chunk: { type: 'finish', reason: { kind: finishKind } } })
  return records
}

/** Normalized logical item derived from a stream of ACP `session/load` updates. */
type ReplayItem =
  | { readonly kind: 'user'; readonly text: string; readonly fp: string }
  | { readonly kind: 'thought'; readonly text: string; readonly fp: string }
  | { readonly kind: 'text'; readonly text: string; readonly fp: string }
  | {
    readonly kind: 'tool'
    readonly callId: ToolCallId
    readonly name: string
    readonly argsJson: string
    readonly output: string
    readonly isError: boolean
    readonly fp: string
  }

/**
 * Group raw ACP `session/load` updates into canonical logical items (merging
 * adjacent text/thought chunks and folding `tool_call` + `tool_call_update`).
 */
export function normalizeReplayUpdates(updates: readonly AcpSessionUpdate[]): ReplayItem[] {
  const items: ReplayItem[] = []
  let userBuf = ''
  let thoughtBuf = ''
  let textBuf = ''
  const toolIndexById = new Map<string, number>()

  const flushUser = (): void => {
    if (userBuf.length === 0) return
    const text = userBuf
    userBuf = ''
    items.push({ kind: 'user', text, fp: `u:${hashText(text)}` })
  }

  const flushThought = (): void => {
    if (thoughtBuf.length === 0) return
    const text = thoughtBuf
    thoughtBuf = ''
    items.push({ kind: 'thought', text, fp: `r:${hashText(text)}` })
  }

  const flushText = (): void => {
    if (textBuf.length === 0) return
    const text = textBuf
    textBuf = ''
    items.push({ kind: 'text', text, fp: `a:${hashText(text)}` })
  }

  for (const update of updates) {
    switch (update.sessionUpdate) {
      case 'user_message_chunk': {
        const content = update.content as { text?: unknown } | undefined
        const text = typeof content?.text === 'string' ? content.text : ''
        if (text.length > 0) {
          flushThought()
          flushText()
          userBuf += text
        }
        break
      }
      case 'agent_thought_chunk': {
        const content = update.content as { text?: unknown } | undefined
        const text = typeof content?.text === 'string' ? content.text : ''
        if (text.length > 0) {
          flushUser()
          flushText()
          thoughtBuf += text
        }
        break
      }
      case 'agent_message_chunk': {
        const content = update.content as { text?: unknown } | undefined
        const text = typeof content?.text === 'string' ? content.text : ''
        if (text.length > 0) {
          flushUser()
          flushThought()
          textBuf += text
        }
        break
      }
      case 'tool_call':
      case 'tool_call_update': {
        flushUser()
        flushThought()
        flushText()
        const tc = update as AcpToolCallUpdate
        const callId = brandString<ToolCallId>(tc.toolCallId)
        const existingIdx = toolIndexById.get(tc.toolCallId)
        if (existingIdx !== undefined && items[existingIdx]?.kind === 'tool') {
          const prev = items[existingIdx]
          if (tc.status === 'completed' || tc.status === 'failed') {
            items[existingIdx] = {
              ...prev,
              output: extractOutput(tc),
              isError: tc.status === 'failed',
            }
          }
        } else {
          const idx = items.length
          toolIndexById.set(tc.toolCallId, idx)
          items.push({
            kind: 'tool',
            callId,
            name: tc.name ?? tc.title ?? 'tool',
            argsJson: formatArgs(tc),
            output: tc.status === 'completed' || tc.status === 'failed' ? extractOutput(tc) : 'Completed.',
            isError: tc.status === 'failed',
            fp: `t:${tc.toolCallId}`,
          })
        }
        break
      }
      default:
        break
    }
  }

  flushUser()
  flushThought()
  flushText()
  return items
}

/**
 * Build the set/sequence of already-recorded item fingerprints from an existing
 * DSH `Session` log so we only append genuinely new updates.
 */
function collectRecordedFingerprints(events: readonly SessionEvent[]): {
  readonly lastTurn: number
  readonly firstHumanUserSeq: SessionSeq | undefined
  readonly currentTitle: string | undefined
  readonly hasUserTitle: boolean
  readonly seenToolIds: Set<string>
  readonly sequence: string[]
} {
  let lastTurn = 0
  let firstHumanUserSeq: SessionSeq | undefined
  let currentTitle: string | undefined
  let hasUserTitle = false
  const seenToolIds = new Set<string>()
  const sequence: string[] = []

  for (const event of events) {
    if (event.type === 'turn/start') {
      if (event.data.turn > lastTurn) lastTurn = event.data.turn
    } else if (event.type === 'user/message' && event.data.source.kind === 'user') {
      if (firstHumanUserSeq === undefined) firstHumanUserSeq = event.seq
      const text = event.data.content
        .filter((b): b is Extract<ContentBlock, { type: 'text' }> => b.type === 'text')
        .map(b => b.text)
        .join('')
      if (text.trim().length > 0) sequence.push(`u:${hashText(text)}`)
    } else if (event.type === 'assistant/message') {
      for (const block of event.data.message.content) {
        if (block.type === 'reasoning' && block.text.trim().length > 0) {
          sequence.push(`r:${hashText(block.text)}`)
        } else if (block.type === 'text' && block.text.trim().length > 0) {
          sequence.push(`a:${hashText(block.text)}`)
        } else if (block.type === 'tool-call') {
          seenToolIds.add(block.id)
          sequence.push(`t:${block.id}`)
        }
      }
    } else if (event.type === 'session/title') {
      currentTitle = event.data.title
      if (event.data.source.kind === 'user') hasUserTitle = true
    }
  }

  return { lastTurn, firstHumanUserSeq, currentTitle, hasUserTitle, seenToolIds, sequence }
}

/**
 * Find the suffix of `items` not yet present in `existingEvents`.
 *
 * Uses ordered subsequence matching against the existing session's fingerprints
 * (resilient to minor whitespace/formatting differences or skipped thoughts),
 * plus exact `toolCallId` deduplication so no tool call is ever duplicated.
 */
function findUnrecordedItems(
  items: readonly ReplayItem[],
  existing: ReturnType<typeof collectRecordedFingerprints>,
): ReplayItem[] {
  if (existing.sequence.length === 0) return [...items]

  // Walk through `items` advancing a pointer through `existing.sequence` whenever
  // a fingerprint matches; the cut is right after the last matched item.
  let seqCursor = 0
  let lastMatchedItemIdx = -1
  for (let i = 0; i < items.length && seqCursor < existing.sequence.length; i += 1) {
    const fp = items[i].fp
    // Look ahead up to 12 slots in `existing.sequence` to tolerate occasional
    // non-matching synthetic/interrupted records.
    const maxLook = Math.min(existing.sequence.length, seqCursor + 12)
    for (let j = seqCursor; j < maxLook; j += 1) {
      if (existing.sequence[j] === fp) {
        seqCursor = j + 1
        lastMatchedItemIdx = i
        break
      }
    }
  }

  // Also ensure we never re-emit a tool call whose callId was already recorded.
  const suffix = items.slice(lastMatchedItemIdx + 1)
  return suffix.filter(item => item.kind !== 'tool' || !existing.seenToolIds.has(item.callId))
}

/**
 * Append only the unrecorded suffix of `updates` onto a DSH `Session` (either a
 * fresh independent session or an existing live/restored session).
 *
 * Strictly append-only and enforces every DSH v4 lifecycle invariant:
 * - `turn/start` starts at `lastTurn + 1`
 * - `request/context` occurs inside an open turn
 * - `assistant/message` (advertising tool-call blocks) precedes `tool/call` and `tool/result`
 * - `session/title` cites `firstHumanUserSeq` when `source.kind === 'provider'`
 *
 * @returns true when at least one new event was appended to `session`.
 */
export function appendUpdatesToSession(
  session: Session,
  updates: readonly AcpSessionUpdate[],
  modelId: string,
  title?: string,
): boolean {
  const existingEvents = session.snapshotEvents()
  const existing = collectRecordedFingerprints(existingEvents)
  const items = normalizeReplayUpdates(updates)
  const unseen = findUnrecordedItems(items, existing)

  let appendedAny = false
  let turn = existing.lastTurn
  let step = 0
  let inTurn = false
  let inStep = false
  let contextLogged = existingEvents.some(e => e.type === 'request/context')
  let firstHumanUserSeq = existing.firstHumanUserSeq

  let pendingReasoning = ''
  let pendingText = ''
  const pendingTools: Extract<ReplayItem, { kind: 'tool' }>[] = []
  const stepToolIds = new Set<string>()

  const ensureTurn = (): void => {
    if (inTurn) return
    turn += 1
    step = 0
    inTurn = true
    session.append('turn/start', { turn })
    appendedAny = true
  }

  const ensureStep = (): void => {
    ensureTurn()
    if (inStep) return
    step += 1
    inStep = true
    stepToolIds.clear()
    session.append('step/start', { turn, step })
    appendedAny = true
    if (!contextLogged) {
      contextLogged = true
      session.append('request/context', {
        provider: AGY_PROVIDER_ID,
        model: modelId,
        contextWindow: 1_048_576,
      })
    }
  }

  const flushAssistantStep = (closeTurnAfter: boolean): void => {
    const blocks: ContentBlock[] = []
    if (pendingReasoning.length > 0) {
      blocks.push({ type: 'reasoning', text: pendingReasoning })
      pendingReasoning = ''
    }
    if (pendingText.length > 0) {
      blocks.push({ type: 'text', text: pendingText })
      pendingText = ''
    }
    const toolEntries = pendingTools.splice(0, pendingTools.length)
    for (const tool of toolEntries) {
      blocks.push({ type: 'tool-call', id: tool.callId, name: tool.name, arguments: tool.argsJson })
    }

    if (blocks.length > 0) {
      ensureStep()
      const finishKind = toolEntries.length > 0 ? 'tool-calls' : 'stop'
      session.append('assistant/message', {
        turn,
        step,
        message: createAssistantMessage({
          content: blocks,
          source: { provider: AGY_PROVIDER_ID, model: modelId },
        }),
        stream: synthesizeStream(blocks, finishKind),
      }, { surfaceOp: 'append' })
      appendedAny = true

      for (const tool of toolEntries) {
        session.append('tool/call', {
          turn,
          step,
          callId: tool.callId,
          name: tool.name,
          arguments: tool.argsJson,
        })
        session.append('tool/result', {
          turn,
          step,
          message: createToolResultMessage({
            callId: tool.callId,
            content: [{ type: 'text', text: tool.output }],
            isError: tool.isError,
          }),
        }, { surfaceOp: 'append' })
      }
    }

    if (inStep) {
      session.append('step/end', { turn, step })
      inStep = false
    }
    if (closeTurnAfter && inTurn) {
      session.append('turn/end', { turn, reason: { kind: 'completed' } })
      inTurn = false
    }
  }

  for (const item of unseen) {
    switch (item.kind) {
      case 'user': {
        if (inTurn || pendingReasoning.length > 0 || pendingText.length > 0 || pendingTools.length > 0) {
          flushAssistantStep(true)
        }
        ensureStep()
        const userEvent = session.append('user/message', createUserMessage({
          content: [{ type: 'text', text: item.text }],
          source: { kind: 'user' },
        }), { surfaceOp: 'append' })
        if (firstHumanUserSeq === undefined) firstHumanUserSeq = userEvent.seq
        appendedAny = true
        break
      }
      case 'thought': {
        if (pendingTools.length > 0) flushAssistantStep(false)
        pendingReasoning += pendingReasoning.length > 0 ? `\n${item.text}` : item.text
        break
      }
      case 'text': {
        if (pendingTools.length > 0) flushAssistantStep(false)
        pendingText += item.text
        break
      }
      case 'tool': {
        if (stepToolIds.has(item.callId)) {
          flushAssistantStep(false)
        }
        stepToolIds.add(item.callId)
        pendingTools.push(item)
        break
      }
    }
  }

  flushAssistantStep(true)

  // Update title whenever upstream title changed (including renames without new messages),
  // unless the user manually renamed the session inside DSH Web.
  if (title !== undefined && !existing.hasUserTitle) {
    const normalized = truncateTitleUtf8(title.replace(/\s+/g, ' ').trim(), 80)
    if (normalized.length > 0 && normalized !== existing.currentTitle) {
      if (firstHumanUserSeq !== undefined) {
        session.append('session/title', {
          title: normalized,
          messageSeqs: [firstHumanUserSeq],
          source: { kind: 'provider', provider: SessionTitleProviderId('antigravity') },
        })
        appendedAny = true
      } else if (existingEvents.length > 0 || appendedAny) {
        session.append('session/title', {
          title: normalized,
          messageSeqs: [],
          source: { kind: 'user' },
        })
        appendedAny = true
      }
    }
  }

  return appendedAny
}

/** Backwards-compatible alias for fresh-session replay. */
export function replayUpdatesToSession(
  session: Session,
  updates: readonly AcpSessionUpdate[],
  modelId: string,
  title?: string,
): boolean {
  return appendUpdatesToSession(session, updates, modelId, title)
}

function parseTimestamp(iso: string | undefined): number {
  if (iso === undefined) return Date.now()
  const ms = Date.parse(iso)
  return Number.isFinite(ms) && ms >= 0 ? Math.trunc(ms) : Date.now()
}

async function listAllAgySessions(client: AgyAcpClient, limit: number): Promise<AcpListedSession[]> {
  const collected: AcpListedSession[] = []
  let cursor: string | undefined
  while (collected.length < limit) {
    const page = await client.listSessions(cursor)
    const items = page.sessions ?? []
    if (items.length === 0) break
    collected.push(...items)
    if (page.nextCursor === undefined || page.nextCursor.length === 0 || page.nextCursor === cursor) break
    cursor = page.nextCursor
  }
  return collected
    .sort((a, b) => parseTimestamp(b.updatedAt) - parseTimestamp(a.updatedAt))
    .slice(0, limit)
    .reverse()
}

async function ensureWorkspaceAttached(ctx: Context, cwd: string, sessionId: SessionId): Promise<void> {
  const workspaces = ctx.get('workspaceRegistry')
  if (workspaces === undefined) return
  if (!existsSync(cwd)) return
  try {
    const existing = workspaces.list().find(ws => ws.path === cwd)
    const workspace = existing ?? await workspaces.create(cwd)
    if (!workspace.sessionIds.includes(sessionId)) {
      await workspace.attachSession(sessionId)
    }
  } catch (error: unknown) {
    ctx.logger.warn(`[agy-acp] failed to attach imported session "${sessionId}" to workspace "${cwd}": ${errorChain(error)}`)
  }
}

function warmProjectionCache(ctx: Context, session: Session, inheritedEventCount = SessionLogOffset(0)): void {
  const projCache = ctx.get('sessionProjectionCache')
  if (projCache === undefined) return
  try {
    projCache.coldSnapshot(session.header, inheritedEventCount, session.snapshotEvents())
  } catch (error: unknown) {
    ctx.logger.warn(`[agy-acp] failed to warm projection cache for "${session.id}": ${errorChain(error)}`)
  }
}

async function warmExistingProjectionCache(ctx: Context, sessionId: SessionId): Promise<void> {
  const persistence = ctx.get('sessionPersistence')
  const projCache = ctx.get('sessionProjectionCache')
  if (persistence === undefined || projCache === undefined) return
  const snap = await persistence.stat(sessionId)
  if (snap === undefined) return
  if (projCache.cachedSnapshot(snap.header) !== undefined) return
  try {
    const handle = await persistence.open(sessionId, 'read')
    try {
      const restored = await handle.read()
      projCache.coldSnapshot(handle.header, handle.inheritedEventCount, restored.events)
    } finally {
      await handle.close()
    }
  } catch {
    // Best-effort cache warm.
  }
}

/**
 * Sync existing `agy` conversations into DSH's persistence, projection cache,
 * and workspace sidebar.
 *
 * When an `agy` conversation advances externally (e.g. via `agy` CLI/IDE or an
 * asynchronous background task), this appends ONLY the unrecorded delta:
 * - onto the **live** DSH session if open & idle (streaming live to the browser!)
 * - onto the **cold** persisted DSH session otherwise (strictly append-only!)
 */
const SYNC_QUIESCENCE_MS = 2_500

export async function syncAgyHistory(ctx: Context, options: HistorySyncOptions): Promise<HistorySyncResult> {
  const persistence = ctx.get('sessionPersistence')
  if (persistence === undefined) {
    return { listed: 0, imported: 0, refreshed: 0, skipped: 0, modelsDiscovered: false }
  }

  const useDiskScan = options.agyDataDir !== undefined || options.createSyncClient !== undefined
  const agyDataDir = options.agyDataDir ?? defaultAgyDataDir()
  const diskSnapshot = useDiskScan ? scanAgyDiskSnapshot(agyDataDir) : undefined
  const tracker = options.tracker

  // Fast path: when we have a local Antigravity conversations directory and
  // nothing on disk changed since the previous tick, avoid spawning `agy acp`
  // or making any RPCs at all (~0% idle CPU, zero stale in-memory cache).
  if (diskSnapshot !== undefined && !options.forceFullScan) {
    let anyDirty = diskSnapshot.summariesSig !== tracker?.lastSummariesSig
    if (!anyDirty) {
      const now = Date.now()
      for (const [agyId, sig] of diskSnapshot.conversations.entries()) {
        const boundDshId = options.bindings.findByAgySessionId(agyId)
        if (boundDshId !== undefined) {
          const binding = options.bindings.get(boundDshId)
          if (binding?.diskSig !== sig) {
            anyDirty = true
            break
          }
          if (
            binding?.syncedAt !== undefined
            && binding.syncedAt < binding.updatedAt + SYNC_QUIESCENCE_MS
            && now >= binding.updatedAt + SYNC_QUIESCENCE_MS
          ) {
            anyDirty = true
            break
          }
        } else if (tracker?.emptyDiskSigs.get(agyId) !== sig) {
          anyDirty = true
          break
        }
      }
    }
    if (!anyDirty) {
      return { listed: 0, imported: 0, refreshed: 0, skipped: 0, modelsDiscovered: false }
    }
  }

  const ephemeralClient = options.createSyncClient?.()
  const client = ephemeralClient ?? options.client
  if (client === undefined) {
    return { listed: 0, imported: 0, refreshed: 0, skipped: 0, modelsDiscovered: false }
  }

  let imported = 0
  let refreshed = 0
  let skipped = 0
  let modelsDiscovered = false
  let listedCount = 0

  try {
    const sessions = await listAllAgySessions(client, options.limit)
    listedCount = sessions.length

    if (diskSnapshot !== undefined && tracker !== undefined) {
      const listedIds = new Set(sessions.map(s => s.sessionId))
      for (const [agyId, sig] of diskSnapshot.conversations.entries()) {
        if (!listedIds.has(agyId)) {
          tracker.emptyDiskSigs.set(agyId, sig)
        } else {
          tracker.emptyDiskSigs.delete(agyId)
        }
      }
    }

    for (const item of sessions) {
      try {
        const alreadyBoundId = options.bindings.findByAgySessionId(item.sessionId)
        const dshSessionId = brandString<SessionId>(alreadyBoundId ?? `agy-${item.sessionId}`)
        const resolvedCwd = item.cwd !== undefined && existsSync(item.cwd) ? item.cwd : process.cwd()
        const upstreamUpdatedAt = parseTimestamp(item.updatedAt)

        const existing = await persistence.stat(dshSessionId)
        const binding = options.bindings.get(dshSessionId)
        const liveSession = ctx.get('sessions')?.get(dshSessionId)
        const liveAgent = ctx.get('agents')?.get(dshSessionId)
        const liveIngestor = options.getLiveIngestor?.(dshSessionId)

        // Skip if DSH itself is actively driving a turn. When sharing the
        // interactive client (no ephemeral reader), also skip sessions with an
        // active ACP stream so `session/close` cannot sever them.
        if (
          (liveAgent !== undefined && liveAgent.status === 'running')
          || (ephemeralClient === undefined && liveIngestor?.hasActiveAcpStream)
        ) {
          skipped += 1
          continue
        }

        // Snapshot disk signature BEFORE `loadSession` so any concurrent write
        // during load will still differ on the next poll tick and be caught up.
        const diskSigBefore = useDiskScan ? getConversationDiskSig(item.sessionId, agyDataDir) : undefined
        const diskChanged = diskSigBefore !== undefined && binding?.diskSig !== diskSigBefore
        const titleChanged = item.title !== undefined
          && item.title.trim().length > 0
          && binding?.title !== item.title

        const lastRecordedUpdatedAt = binding?.updatedAt ?? existing?.header.createdAt ?? 0
        const now = Date.now()
        // `agy acp` reports `updatedAt` with 1-second granularity. If our last
        // sync ran during the same second as `upstreamUpdatedAt`, run one final
        // catch-up sync after the quiescence window so late-in-second messages
        // are never missed.
        const needsQuiescenceCatchUp = binding !== undefined
          && binding.syncedAt !== undefined
          && binding.syncedAt < upstreamUpdatedAt + SYNC_QUIESCENCE_MS
          && now >= upstreamUpdatedAt + SYNC_QUIESCENCE_MS

        const isStale = existing !== undefined
          && (diskChanged || titleChanged || upstreamUpdatedAt > lastRecordedUpdatedAt || needsQuiescenceCatchUp)

        if (existing !== undefined && !isStale) {
          await ensureWorkspaceAttached(ctx, existing.header.cwd ?? resolvedCwd, dshSessionId)
          if (liveSession === undefined) {
            await warmExistingProjectionCache(ctx, dshSessionId)
          }
          skipped += 1
          continue
        }

        const updates: AcpSessionUpdate[] = []
        let modelId = 'gemini-4-neon-high'
        const syncStartedAt = Date.now()
        try {
          const loaded = await client.loadSession(item.sessionId, resolvedCwd, (update) => {
            updates.push(update)
          })
          if (loaded.models?.availableModels !== undefined && loaded.models.availableModels.length > 0) {
            options.onModelsDiscovered(loaded.models.availableModels, loaded.models.currentModelId)
            modelsDiscovered = true
          }
          if (loaded.models?.currentModelId !== undefined && loaded.models.currentModelId.length > 0) {
            modelId = loaded.models.currentModelId
          }
        } catch (error: unknown) {
          ctx.logger.warn(`[agy-acp] skipping agy session "${item.sessionId}" (load failed): ${errorChain(error)}`)
          skipped += 1
          continue
        } finally {
          await client.closeSession(item.sessionId)
        }

        // Case 1: Session is LIVE and idle inside DSH -> append delta directly to the live session!
        if (liveSession !== undefined) {
          if (liveIngestor === undefined) {
            skipped += 1
            continue
          }
          const changed = await liveIngestor.ingestExternalUpdates(updates, modelId, item.title)
          const firstUserMsgId = extractFirstUserMsgId(liveSession.snapshotEvents())
          options.bindings.set(dshSessionId, {
            agySessionId: item.sessionId,
            cwd: resolvedCwd,
            updatedAt: upstreamUpdatedAt,
            syncedAt: syncStartedAt,
            ...(diskSigBefore === undefined ? {} : { diskSig: diskSigBefore }),
            ...(item.title === undefined ? {} : { title: item.title }),
            ...(firstUserMsgId === undefined ? {} : { firstUserMsgId }),
          })
          if (changed) refreshed += 1
          else skipped += 1
          continue
        }

        // Case 2: Session already exists on disk (COLD) -> strictly append delta events!
        if (existing !== undefined) {
          let handle
          try {
            handle = await persistence.open(dshSessionId, 'write')
          } catch {
            // Another writer (e.g. concurrent browser open) claimed it; retry next tick.
            skipped += 1
            continue
          }
          let changed = false
          let firstUserMsgId: string | undefined
          try {
            const restored = await handle.read()
            const persistedCount = restored.events.length
            const closers = interruptedTurnClosers(restored.events)
            const seed = closers.length > 0 ? [...restored.events, ...closers] : restored.events
            const working = Session.fromRestore(
              dshSessionId,
              seed,
              handle.header,
              handle.inheritedEventCount,
              restored.eventState,
            )
            changed = appendUpdatesToSession(working, updates, modelId, item.title)
            firstUserMsgId = extractFirstUserMsgId(working.snapshotEvents())
            if (changed) {
              // Slice from `persistedCount` (NOT `working.snapshotEvents().length`),
              // so any `interruptedTurnClosers` or `session/end-seed` synthesized
              // by `Session.fromRestore` are written contiguously without a seq gap.
              const suffix = working.snapshotEvents(SessionLogOffset(persistedCount))
              if (suffix.length > 0) {
                await handle.append(suffix)
                await handle.flush()
              }
              warmProjectionCache(ctx, working, handle.inheritedEventCount)
            }
          } finally {
            await handle.close()
          }
          options.bindings.set(dshSessionId, {
            agySessionId: item.sessionId,
            cwd: resolvedCwd,
            updatedAt: upstreamUpdatedAt,
            syncedAt: syncStartedAt,
            ...(diskSigBefore === undefined ? {} : { diskSig: diskSigBefore }),
            ...(item.title === undefined ? {} : { title: item.title }),
            ...(firstUserMsgId === undefined ? {} : { firstUserMsgId }),
          })
          await ensureWorkspaceAttached(ctx, existing.header.cwd ?? resolvedCwd, dshSessionId)
          if (changed) refreshed += 1
          else skipped += 1
          continue
        }

        // Case 3: Brand-new historical `agy` session -> create, persist, warm title cache, attach workspace!
        const independent = Session.create(dshSessionId, undefined, {
          version: SESSION_FORMAT_VERSION,
          id: dshSessionId,
          createdAt: upstreamUpdatedAt,
          cwd: resolvedCwd,
          isSeeded: false,
        })

        const populated = appendUpdatesToSession(independent, updates, modelId, item.title)
        if (!populated) {
          if (diskSigBefore !== undefined) {
            tracker?.emptyDiskSigs.set(item.sessionId, diskSigBefore)
          }
          skipped += 1
          continue
        }

        const handle = await persistence.create(independent.header)
        try {
          const events = independent.snapshotEvents()
          if (events.length > 0) {
            await handle.append(events)
          }
          await handle.flush()
        } finally {
          await handle.close()
        }

        warmProjectionCache(ctx, independent)

        const firstUserMsgId = extractFirstUserMsgId(independent.snapshotEvents())
        options.bindings.set(dshSessionId, {
          agySessionId: item.sessionId,
          cwd: resolvedCwd,
          updatedAt: upstreamUpdatedAt,
          syncedAt: syncStartedAt,
          ...(diskSigBefore === undefined ? {} : { diskSig: diskSigBefore }),
          ...(item.title === undefined ? {} : { title: item.title }),
          ...(firstUserMsgId === undefined ? {} : { firstUserMsgId }),
        })

        await ensureWorkspaceAttached(ctx, resolvedCwd, dshSessionId)
        imported += 1
      } catch (error: unknown) {
        ctx.logger.warn(`[agy-acp] failed to sync agy session "${item.sessionId}": ${errorChain(error)}`)
        skipped += 1
      }
    }

    // On startup, if every listed session was already up-to-date, discover
    // available models by briefly resuming one idle session instead of creating
    // an empty dummy session.
    if (options.discoverModels && !modelsDiscovered && sessions.length > 0) {
      for (let i = sessions.length - 1; i >= 0; i -= 1) {
        const candidate = sessions[i]
        const boundId = options.bindings.findByAgySessionId(candidate.sessionId)
        const dshId = brandString<SessionId>(boundId ?? `agy-${candidate.sessionId}`)
        const liveAgent = ctx.get('agents')?.get(dshId)
        const liveIngestor = options.getLiveIngestor?.(dshId)
        if (
          (liveAgent !== undefined && liveAgent.status === 'running')
          || (ephemeralClient === undefined && liveIngestor?.hasActiveAcpStream)
        ) {
          continue
        }
        const cwd = candidate.cwd !== undefined && existsSync(candidate.cwd) ? candidate.cwd : process.cwd()
        try {
          const resumed = await client.resumeSession(candidate.sessionId, cwd, [])
          if (resumed.models?.availableModels !== undefined && resumed.models.availableModels.length > 0) {
            options.onModelsDiscovered(resumed.models.availableModels, resumed.models.currentModelId)
            modelsDiscovered = true
          }
        } catch {
          // Try next candidate or let startup fallback handle it.
        } finally {
          await client.closeSession(candidate.sessionId)
        }
        if (modelsDiscovered) break
      }
    }

    if (diskSnapshot !== undefined && tracker !== undefined) {
      tracker.lastSummariesSig = diskSnapshot.summariesSig
    }
  } finally {
    if (ephemeralClient !== undefined) {
      await ephemeralClient.dispose().catch(() => {})
    }
  }

  return { listed: listedCount, imported, refreshed, skipped, modelsDiscovered }
}
