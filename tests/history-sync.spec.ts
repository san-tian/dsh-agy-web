import { describe, expect, it } from 'vitest'
import { brandString } from '@deepseek-ai/dsh-brand'
import { SESSION_FORMAT_VERSION, Session, type SessionId } from '@deepseek-ai/dsh-session'
import { replayUpdatesToSession } from '../src/history-sync.js'
import type { AcpSessionUpdate } from '../src/acp-client.js'

describe('replayUpdatesToSession', () => {
  it('reconstructs multi-turn history with thoughts, tool calls, results, and title', () => {
    const id = brandString<SessionId>('agy-test-replay')
    const session = Session.create(id, undefined, {
      version: SESSION_FORMAT_VERSION,
      id,
      createdAt: 1_700_000_000_000,
      cwd: '/tmp',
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

    const titleEvent = events.find(e => e.type === 'session/title')
    expect(titleEvent?.type === 'session/title' ? titleEvent.data.title : '').toBe('Echo Hi Demo')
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
})
