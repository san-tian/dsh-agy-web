import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import { brandString } from '@deepseek-ai/dsh-brand'
import SessionStore, { SESSION_FORMAT_VERSION, Session, type SessionId } from '@deepseek-ai/dsh-session'
import * as SessionPersistenceJsonl from '@deepseek-ai/dsh-session-persistence-jsonl'
import { appendUpdatesToSession, replayUpdatesToSession } from '../src/history-sync.js'
import type { AcpSessionUpdate } from '../src/acp-client.js'

const tempDirs: string[] = []

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('replayUpdatesToSession', () => {
  it('reconstructs multi-turn history that passes DSH v4 JSONL cold-read validation', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'dsh-agy-replay-'))
    tempDirs.push(dir)

    const id = brandString<SessionId>('agy-test-replay')
    const session = Session.create(id, undefined, {
      version: SESSION_FORMAT_VERSION,
      id,
      createdAt: 1_700_000_000_000,
      cwd: dir,
      isSeeded: false,
    })

    const updates: AcpSessionUpdate[] = [
      { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Run echo hi' } },
      { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Running command...' } },
      {
        sessionUpdate: 'tool_call',
        toolCallId: 'call_1',
        name: 'run_command',
        status: 'completed',
        rawInput: { CommandLine: 'echo hi' },
        content: [{ type: 'content', content: { type: 'text', text: 'hi\n' } }],
      },
      {
        sessionUpdate: 'tool_call',
        toolCallId: 'call_2',
        name: 'read_file',
        status: 'completed',
        rawInput: { Path: '/tmp/a.txt' },
        content: [{ type: 'content', content: { type: 'text', text: 'hello' } }],
      },
      { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Output was: ' } },
      { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'hi' } },
      { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Thanks!' } },
      { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'You are welcome.' } },
    ]

    const populated = replayUpdatesToSession(session, updates, 'gemini-4-neon-high', 'Echo Hi Demo')
    expect(populated).toBe(true)

    const events = session.snapshotEvents()
    const types = events.map(e => e.type)

    expect(types.filter(t => t === 'turn/start')).toHaveLength(2)
    expect(types.filter(t => t === 'turn/end')).toHaveLength(2)
    expect(types.filter(t => t === 'user/message')).toHaveLength(2)
    expect(types).toContain('tool/call')
    expect(types).toContain('tool/result')
    expect(types).toContain('session/title')
    expect(types).not.toContain('system/message')

    // Round-trip through real DSH v4 JSONL persistence to enforce every SessionFormatError invariant.
    const ctx = new Context()
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionPersistenceJsonl, { root: join(dir, 'sessions') })
    try {
      const writeHandle = await ctx.sessionPersistence.create(session.header)
      await writeHandle.append(events)
      await writeHandle.flush()
      await writeHandle.close()

      const readHandle = await ctx.sessionPersistence.open(id, 'read')
      const restored = await readHandle.read()
      await readHandle.close()

      expect(restored.events).toHaveLength(events.length)
      const titleEvent = restored.events.find(e => e.type === 'session/title')
      expect(titleEvent?.type === 'session/title' ? titleEvent.data.title : '').toBe('Echo Hi Demo')
    } finally {
      await ctx.fiber.dispose()
    }
  })

  it('returns false for empty sessions with no messages', () => {
    const id = brandString<SessionId>('agy-empty')
    const session = Session.create(id, undefined, {
      version: SESSION_FORMAT_VERSION,
      id,
      createdAt: 1_700_000_000_000,
      cwd: '/tmp',
      isSeeded: false,
    })
    expect(replayUpdatesToSession(session, [], 'gemini-4-neon-high', 'Empty')).toBe(false)
  })

  it('appends only unseen background-task continuations and new turns idempotently (V4 valid)', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'dsh-agy-inc-'))
    tempDirs.push(dir)

    const id = brandString<SessionId>('agy-incremental-test')
    const session = Session.create(id, undefined, {
      version: SESSION_FORMAT_VERSION,
      id,
      createdAt: 1_700_000_000_000,
      cwd: dir,
      isSeeded: false,
    })

    // Initial snapshot captured while background task is mid-flight (no final reply yet)
    const initialUpdates: AcpSessionUpdate[] = [
      { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Run build in background' } },
      {
        sessionUpdate: 'tool_call',
        toolCallId: 'bg_1',
        name: 'run_command',
        status: 'completed',
        rawInput: { CommandLine: 'npm run build' },
        content: [{ type: 'content', content: { type: 'text', text: 'Tool is running as a background task' } }],
      },
    ]

    expect(appendUpdatesToSession(session, initialUpdates, 'gemini-4-neon-high', 'Background Build')).toBe(true)
    // Repeating the exact same snapshot must be a no-op
    expect(appendUpdatesToSession(session, initialUpdates, 'gemini-4-neon-high', 'Background Build')).toBe(false)

    // Later, the background task finishes, wakes up the agent, and a second user turn occurs
    const expandedUpdates: AcpSessionUpdate[] = [
      ...initialUpdates,
      { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Background build succeeded.' } },
      { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Build finished cleanly!' } },
      { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Great, run tests' } },
      { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'All tests passed.' } },
    ]

    expect(appendUpdatesToSession(session, expandedUpdates, 'gemini-4-neon-high', 'Background Build')).toBe(true)
    // Repeating again is still idempotent
    expect(appendUpdatesToSession(session, expandedUpdates, 'gemini-4-neon-high', 'Background Build')).toBe(false)

    const events = session.snapshotEvents()
    // Exactly 1 tool/call (never duplicated) and 2 user messages
    expect(events.filter(e => e.type === 'tool/call')).toHaveLength(1)
    expect(events.filter(e => e.type === 'user/message')).toHaveLength(2)
    expect(events.filter(e => e.type === 'assistant/message' && e.data.message.content.some(b => b.type === 'text'))).toHaveLength(2)

    // Validate through real DSH v4 JSONL persistence
    const ctx = new Context()
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionPersistenceJsonl, { root: join(dir, 'sessions') })
    try {
      const wh = await ctx.sessionPersistence.create(session.header)
      await wh.append(events)
      await wh.flush()
      await wh.close()

      const rh = await ctx.sessionPersistence.open(id, 'read')
      const restored = await rh.read()
      await rh.close()
      expect(restored.events).toHaveLength(events.length)
    } finally {
      await ctx.fiber.dispose()
    }
  })
})
