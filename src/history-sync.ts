/**
 * Synchronizes existing Google Antigravity (`agy acp`) conversations into
 * DeepSeek Harness's native session persistence & workspace sidebar.
 *
 * Uses `session/list` to discover historical `agy` sessions, replays their
 * history via `session/load` into canonical DSH `SessionEvent`s, persists them
 * through DSH's `SessionPersistence`, attaches them to their matching
 * `WorkspaceRegistry` workspace, and records DSH <-> ACP bindings so clicking
 * any imported conversation in the sidebar immediately shows full history and
 * resumes natively via `session/resume`.
 */

import { existsSync } from 'node:fs'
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
import { SESSION_FORMAT_VERSION, Session, type SessionId, type SessionSeq } from '@deepseek-ai/dsh-session'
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

export interface HistorySyncOptions {
  readonly client: AgyAcpClient
  readonly bindings: SessionBindingStore
  readonly limit: number
  readonly onModelsDiscovered: (models: readonly AcpModelInfo[], currentModelId?: string) => void
}

export interface HistorySyncResult {
  readonly listed: number
  readonly imported: number
  readonly skipped: number
  readonly modelsDiscovered: boolean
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

/**
 * Convert an ordered list of ACP `session/load` replay updates into canonical
 * DSH `SessionEvent`s on an independent `Session` instance.
 *
 * @returns true when at least one message or tool call was recorded.
 */
export function replayUpdatesToSession(
  session: Session,
  updates: readonly AcpSessionUpdate[],
  modelId: string,
  title?: string,
): boolean {
  let turn = 0
  let step = 0
  let inTurn = false
  let inStep = false
  let hasAnyContent = false
  let contextLogged = false
  let firstHumanUserSeq: SessionSeq | undefined

  let pendingUserText = ''
  let pendingReasoning = ''
  let pendingText = ''
  const pendingTools = new Map<string, {
    callId: ToolCallId
    name: string
    argsJson: string
    completed?: { output: string; isError: boolean }
  }>()

  const ensureTurn = (): void => {
    if (inTurn) return
    turn += 1
    step = 0
    inTurn = true
    session.append('turn/start', { turn })
  }

  const ensureStep = (): void => {
    ensureTurn()
    if (inStep) return
    step += 1
    inStep = true
    session.append('step/start', { turn, step })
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
    const toolEntries = [...pendingTools.values()]
    pendingTools.clear()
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
      hasAnyContent = true

      for (const tool of toolEntries) {
        session.append('tool/call', {
          turn,
          step,
          callId: tool.callId,
          name: tool.name,
          arguments: tool.argsJson,
        })
        const result = tool.completed ?? { output: 'Completed.', isError: false }
        session.append('tool/result', {
          turn,
          step,
          message: createToolResultMessage({
            callId: tool.callId,
            content: [{ type: 'text', text: result.output }],
            isError: result.isError,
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

  const flushUserText = (): void => {
    if (pendingUserText.length === 0) return
    const text = pendingUserText
    pendingUserText = ''
    if (inTurn) {
      flushAssistantStep(true)
    }
    ensureStep()
    const userEvent = session.append('user/message', createUserMessage({
      content: [{ type: 'text', text }],
      source: { kind: 'user' },
    }), { surfaceOp: 'append' })
    if (firstHumanUserSeq === undefined) {
      firstHumanUserSeq = userEvent.seq
    }
    hasAnyContent = true
  }

  for (const update of updates) {
    switch (update.sessionUpdate) {
      case 'user_message_chunk': {
        const content = update.content as { text?: unknown } | undefined
        const text = typeof content?.text === 'string' ? content.text : ''
        if (text.length > 0) {
          if (pendingReasoning.length > 0 || pendingText.length > 0 || pendingTools.size > 0) {
            flushAssistantStep(true)
          }
          pendingUserText += text
        }
        break
      }
      case 'agent_thought_chunk': {
        flushUserText()
        const content = update.content as { text?: unknown } | undefined
        const text = typeof content?.text === 'string' ? content.text : ''
        if (text.length > 0) pendingReasoning += text
        break
      }
      case 'agent_message_chunk': {
        flushUserText()
        const content = update.content as { text?: unknown } | undefined
        const text = typeof content?.text === 'string' ? content.text : ''
        if (text.length > 0) {
          // If a completed tool batch preceded this assistant text, close the tool step first.
          if (pendingTools.size > 0 && [...pendingTools.values()].every(t => t.completed !== undefined)) {
            flushAssistantStep(false)
          }
          pendingText += text
        }
        break
      }
      case 'tool_call':
      case 'tool_call_update': {
        flushUserText()
        const tc = update as AcpToolCallUpdate
        const callId = brandString<ToolCallId>(tc.toolCallId)
        const existing = pendingTools.get(tc.toolCallId)
        const entry = existing ?? {
          callId,
          name: tc.name ?? tc.title ?? 'tool',
          argsJson: formatArgs(tc),
        }
        if (tc.status === 'completed' || tc.status === 'failed') {
          entry.completed = {
            output: extractOutput(tc),
            isError: tc.status === 'failed',
          }
        }
        pendingTools.set(tc.toolCallId, entry)
        // If all currently tracked tool calls are completed, commit this step cleanly.
        if (entry.completed !== undefined && [...pendingTools.values()].every(t => t.completed !== undefined)) {
          flushAssistantStep(false)
        }
        break
      }
      default:
        break
    }
  }

  flushUserText()
  flushAssistantStep(true)

  if (!hasAnyContent) return false

  if (title !== undefined) {
    const normalized = truncateTitleUtf8(title.replace(/\s+/g, ' ').trim(), 80)
    if (normalized.length > 0) {
      if (firstHumanUserSeq !== undefined) {
        session.append('session/title', {
          title: normalized,
          messageSeqs: [firstHumanUserSeq],
          source: { kind: 'provider', provider: SessionTitleProviderId('antigravity') },
        })
      } else {
        session.append('session/title', {
          title: normalized,
          messageSeqs: [],
          source: { kind: 'user' },
        })
      }
    }
  }

  return true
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
  // Newest first, bounded to `limit`, then imported oldest -> newest so newest end up at top of sidebar.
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

/**
 * Sync existing `agy` conversations into DSH's persistence and workspace list.
 */
export async function syncAgyHistory(ctx: Context, options: HistorySyncOptions): Promise<HistorySyncResult> {
  const persistence = ctx.get('sessionPersistence')
  if (persistence === undefined) {
    return { listed: 0, imported: 0, skipped: 0, modelsDiscovered: false }
  }

  const sessions = await listAllAgySessions(options.client, options.limit)
  let imported = 0
  let skipped = 0
  let modelsDiscovered = false

  for (const item of sessions) {
    const alreadyBoundId = options.bindings.findByAgySessionId(item.sessionId)
    const dshSessionId = brandString<SessionId>(alreadyBoundId ?? `agy-${item.sessionId}`)

    const resolvedCwd = item.cwd !== undefined && existsSync(item.cwd) ? item.cwd : process.cwd()

    const existing = await persistence.stat(dshSessionId)
    if (existing !== undefined) {
      await ensureWorkspaceAttached(ctx, existing.header.cwd ?? resolvedCwd, dshSessionId)
      skipped += 1
      continue
    }

    const updates: AcpSessionUpdate[] = []
    let modelId = 'gemini-4-neon-high'
    try {
      const loaded = await options.client.loadSession(item.sessionId, resolvedCwd, (update) => {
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
      await options.client.closeSession(item.sessionId)
    }

    const createdAt = parseTimestamp(item.updatedAt)
    const independent = Session.create(dshSessionId, undefined, {
      version: SESSION_FORMAT_VERSION,
      id: dshSessionId,
      createdAt,
      cwd: resolvedCwd,
      isSeeded: false,
    })

    const populated = replayUpdatesToSession(independent, updates, modelId, item.title)
    if (!populated) {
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

    options.bindings.set(dshSessionId, {
      agySessionId: item.sessionId,
      cwd: resolvedCwd,
      updatedAt: createdAt,
    })

    await ensureWorkspaceAttached(ctx, resolvedCwd, dshSessionId)
    imported += 1
  }

  return { listed: sessions.length, imported, skipped, modelsDiscovered }
}
