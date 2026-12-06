import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import { brandString } from '@deepseek-ai/dsh-brand'
import SessionStore, { SESSION_FORMAT_VERSION, Session, type SessionId } from '@deepseek-ai/dsh-session'
import * as SessionPersistenceJsonl from '@deepseek-ai/dsh-session-persistence-jsonl'
import {
  appendUpdatesToSession,
  createAgySyncTracker,
  replayUpdatesToSession,
  syncAgyHistory,
} from '../src/history-sync.js'
import type { AcpListedSession, AcpSessionUpdate, AgyAcpClient } from '../src/acp-client.js'
import { SessionBindingStore } from '../src/bindings.js'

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

describe('syncAgyHistory', () => {
  it('appends contiguously onto cold sessions without trailing session/end-seed, isolates errors, and catches up same-second writes', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'dsh-agy-sync-'))
    tempDirs.push(dir)

    const ctx = new Context()
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionPersistenceJsonl, { root: join(dir, 'sessions') })
    try {
      const bindings = new SessionBindingStore(join(dir, 'bindings.json'))
      const t1 = Date.now() - 10_000
      const t2 = Date.now() - 5_000

      // Seed an existing cold session whose last persisted event is NOT `session/end-seed`
      // (simulating a session that had `session/title` / settings events appended after restore).
      const coldId = brandString<SessionId>('agy-cold-noseed')
      const coldSession = Session.create(coldId, undefined, {
        version: SESSION_FORMAT_VERSION,
        id: coldId,
        createdAt: t1,
        cwd: dir,
        isSeeded: false,
      })
      replayUpdatesToSession(
        coldSession,
        [
          { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'First question' } },
          { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'First answer' } },
        ],
        'gemini-4-neon-high',
        'Cold NoSeed',
      )
      // Persist initial events (ends with `session/title`, NOT `session/end-seed`)
      const wh = await ctx.sessionPersistence.create(coldSession.header)
      await wh.append(coldSession.snapshotEvents())
      await wh.flush()
      await wh.close()
      bindings.set(coldId, { agySessionId: 'cold-noseed', cwd: dir, updatedAt: t1, syncedAt: t1 })

      // Also seed a session whose last sync happened during the same second as `t2`,
      // so a late-in-second reply requires quiescence catch-up.
      const qId = brandString<SessionId>('agy-quiesce')
      const qSession = Session.create(qId, undefined, {
        version: SESSION_FORMAT_VERSION,
        id: qId,
        createdAt: t2,
        cwd: dir,
        isSeeded: false,
      })
      replayUpdatesToSession(
        qSession,
        [{ sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Quick ping' } }],
        'gemini-4-neon-high',
        'Quiesce Test',
      )
      const qwh = await ctx.sessionPersistence.create(qSession.header)
      await qwh.append(qSession.snapshotEvents())
      await qwh.flush()
      await qwh.close()
      // Same timestamp as upstream `t2`, synced only 200ms after `t2` (< 2500ms quiescence window)
      bindings.set(qId, { agySessionId: 'quiesce', cwd: dir, updatedAt: t2, syncedAt: t2 + 200 })

      const listed: AcpListedSession[] = [
        { sessionId: 'cold-noseed', cwd: dir, title: 'Cold NoSeed', updatedAt: new Date(t2).toISOString() },
        { sessionId: 'broken-session', cwd: dir, title: 'Broken', updatedAt: new Date(t2 + 1000).toISOString() },
        { sessionId: 'quiesce', cwd: dir, title: 'Quiesce Test', updatedAt: new Date(t2).toISOString() },
        { sessionId: 'brand-new', cwd: dir, title: 'Brand New', updatedAt: new Date(t2 + 2000).toISOString() },
      ]

      const updatesBySession: Record<string, AcpSessionUpdate[]> = {
        'cold-noseed': [
          { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'First question' } },
          { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'First answer' } },
          { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Second question' } },
          { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Second answer' } },
        ],
        'quiesce': [
          { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Quick ping' } },
          { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Late same-second pong!' } },
        ],
        'brand-new': [
          { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Hello new' } },
          { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Hi there' } },
        ],
      }

      const fakeClient = {
        async listSessions() {
          return { sessions: listed }
        },
        async loadSession(sessionId: string, _cwd: string, onUpdate: (u: AcpSessionUpdate) => void) {
          if (sessionId === 'broken-session') throw new Error('simulated backend read error')
          for (const u of updatesBySession[sessionId] ?? []) onUpdate(u)
          return { models: { currentModelId: 'gemini-4-neon-high', availableModels: [] } }
        },
        async closeSession() {},
      } as unknown as AgyAcpClient

      const result = await syncAgyHistory(ctx, {
        client: fakeClient,
        bindings,
        limit: 50,
        onModelsDiscovered: () => {},
      })

      expect(result.imported).toBe(1)
      expect(result.refreshed).toBe(2)
      expect(result.skipped).toBe(1)

      // Cold session with non-`session/end-seed` tail must cold-read cleanly with contiguous seqs!
      const rhCold = await ctx.sessionPersistence.open(coldId, 'read')
      const restoredCold = await rhCold.read()
      await rhCold.close()
      expect(restoredCold.events.filter(e => e.type === 'user/message')).toHaveLength(2)

      // Quiescence catch-up session must now contain the late same-second assistant reply!
      const rhQ = await ctx.sessionPersistence.open(qId, 'read')
      const restoredQ = await rhQ.read()
      await rhQ.close()
      expect(restoredQ.events.some(e => e.type === 'assistant/message')).toBe(true)

      // Brand-new session after the broken session must have been imported despite the earlier failure!
      const rhNew = await ctx.sessionPersistence.open(brandString<SessionId>('agy-brand-new'), 'read')
      const restoredNew = await rhNew.read()
      await rhNew.close()
      expect(restoredNew.events.filter(e => e.type === 'user/message')).toHaveLength(1)
    } finally {
      await ctx.fiber.dispose()
    }
  })

  it('uses disk mtime/size change detection with ephemeral ACP readers (0 spawns when idle, fresh catch-up on .db-wal growth and title renames)', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'dsh-agy-disk-'))
    tempDirs.push(dir)

    const agyDataDir = join(dir, 'agy-data')
    const convDir = join(agyDataDir, 'conversations')
    mkdirSync(convDir, { recursive: true })
    const dbPath = join(convDir, 'sess-1.db')
    const walPath = join(convDir, 'sess-1.db-wal')
    const emptyDbPath = join(convDir, 'empty-probe.db')
    const summariesWalPath = join(agyDataDir, 'conversation_summaries.db-wal')
    writeFileSync(dbPath, 'initial-db-bytes')
    writeFileSync(emptyDbPath, 'empty-probe-bytes')
    writeFileSync(summariesWalPath, 'summaries-v1')

    const ctx = new Context()
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionPersistenceJsonl, { root: join(dir, 'sessions') })
    try {
      const bindings = new SessionBindingStore(join(dir, 'bindings.json'))
      const tracker = createAgySyncTracker()

      let spawns = 0
      let disposes = 0
      let currentTitle = 'Initial Title'
      const fixedUpdatedAt = new Date(Date.now() - 10_000).toISOString()
      let currentUpdates: AcpSessionUpdate[] = [
        { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Hello external agy' } },
      ]

      const createSyncClient = (): AgyAcpClient => {
        spawns += 1
        return {
          async listSessions() {
            return {
              sessions: [
                { sessionId: 'sess-1', cwd: dir, title: currentTitle, updatedAt: fixedUpdatedAt },
              ],
            }
          },
          async loadSession(_id: string, _cwd: string, onUpdate: (u: AcpSessionUpdate) => void) {
            for (const u of currentUpdates) onUpdate(u)
            return { models: { currentModelId: 'gemini-4-neon-high', availableModels: [] } }
          },
          async closeSession() {},
          async dispose() {
            disposes += 1
          },
        } as unknown as AgyAcpClient
      }

      // Tick 1 (startup): spawns 1 ephemeral client, imports sess-1, records empty-probe.db as empty
      const r1 = await syncAgyHistory(ctx, {
        createSyncClient,
        agyDataDir,
        tracker,
        forceFullScan: true,
        bindings,
        limit: 50,
        onModelsDiscovered: () => {},
      })
      expect(r1.imported).toBe(1)
      expect(spawns).toBe(1)
      expect(disposes).toBe(1)

      // Tick 2 (idle): nothing changed on disk -> 0 ephemeral clients spawned!
      const r2 = await syncAgyHistory(ctx, {
        createSyncClient,
        agyDataDir,
        tracker,
        forceFullScan: false,
        bindings,
        limit: 50,
        onModelsDiscovered: () => {},
      })
      expect(r2.listed).toBe(0)
      expect(spawns).toBe(1)

      // Tick 3: external `agy` appends assistant reply into sess-1.db-wal (even with identical updatedAt!)
      currentUpdates = [
        ...currentUpdates,
        { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Full external reply!' } },
      ]
      writeFileSync(walPath, 'wal-data-after-assistant-reply-12345')

      const r3 = await syncAgyHistory(ctx, {
        createSyncClient,
        agyDataDir,
        tracker,
        forceFullScan: false,
        bindings,
        limit: 50,
        onModelsDiscovered: () => {},
      })
      expect(r3.refreshed).toBe(1)
      expect(spawns).toBe(2)
      expect(disposes).toBe(2)

      // Tick 4: user renames the session in `agy` (touches conversation_summaries.db-wal, no new messages)
      currentTitle = 'Renamed Short Title'
      writeFileSync(summariesWalPath, 'summaries-v2-renamed-title')

      const r4 = await syncAgyHistory(ctx, {
        createSyncClient,
        agyDataDir,
        tracker,
        forceFullScan: false,
        bindings,
        limit: 50,
        onModelsDiscovered: () => {},
      })
      expect(r4.refreshed).toBe(1)
      expect(spawns).toBe(3)
      expect(disposes).toBe(3)

      // Tick 5 (idle again): 0 ephemeral clients spawned!
      const r5 = await syncAgyHistory(ctx, {
        createSyncClient,
        agyDataDir,
        tracker,
        forceFullScan: false,
        bindings,
        limit: 50,
        onModelsDiscovered: () => {},
      })
      expect(r5.listed).toBe(0)
      expect(spawns).toBe(3)

      // Verify persisted DSH session has both the external assistant reply AND the renamed title
      const rh = await ctx.sessionPersistence.open(brandString<SessionId>('agy-sess-1'), 'read')
      const restored = await rh.read()
      await rh.close()
      expect(restored.events.some(e => e.type === 'assistant/message')).toBe(true)
      const titles = restored.events.filter(e => e.type === 'session/title').map(e => e.data.title)
      expect(titles.at(-1)).toBe('Renamed Short Title')
    } finally {
      await ctx.fiber.dispose()
    }
  })
})
