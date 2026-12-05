/**
 * Integration tests for native full-tail `session/fork` and mid-conversation
 * seeded fork replay, including DSH v4 JSONL persistence cold-read validation.
 */

import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import AgentRegistry from '@deepseek-ai/dsh-agent'
import { brandString } from '@deepseek-ai/dsh-brand'
import LlmRuntime, { createUserMessage } from '@deepseek-ai/dsh-llm'
import SessionStore, { SessionLogOffset, type SessionId } from '@deepseek-ai/dsh-session'
import { buildForkSeed } from '@deepseek-ai/dsh-session/fork'
import * as SessionPersistenceJsonl from '@deepseek-ai/dsh-session-persistence-jsonl'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import ApprovalService from '@deepseek-ai/dsh-user-approval'
import AgyAcpAgentFactory, { AGY_PROVIDER_ID } from '../src/index.js'

const tempDirs: string[] = []

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

function createForkMockAgy(dir: string): string {
  const script = `
    const readline = require('node:readline');
    const rl = readline.createInterface({ input: process.stdin });
    let nextSid = 1;
    function send(obj) { process.stdout.write(JSON.stringify(obj) + '\\n'); }
    rl.on('line', (line) => {
      const msg = JSON.parse(line);
      if (msg.method === 'initialize') {
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: {
            protocolVersion: 1,
            agentCapabilities: { sessionCapabilities: { resume: {}, fork: {}, close: {} } },
            agentInfo: { name: 'Fork Mock ACP', version: '1.0' },
          },
        });
      } else if (msg.method === 'session/new') {
        const sid = 'acp-new-' + (nextSid++);
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: {
            sessionId: sid,
            models: { availableModels: [{ modelId: 'gemini-4-neon-high', name: 'Gemini 4 Neon (High)' }], currentModelId: 'gemini-4-neon-high' },
          },
        });
      } else if (msg.method === 'session/fork') {
        const sid = 'acp-forked-from-' + msg.params.sessionId;
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: {
            sessionId: sid,
            models: { availableModels: [{ modelId: 'gemini-4-neon-high', name: 'Gemini 4 Neon (High)' }], currentModelId: 'gemini-4-neon-high' },
          },
        });
      } else if (msg.method === 'session/resume') {
        send({ jsonrpc: '2.0', id: msg.id, result: { sessionId: msg.params.sessionId } });
      } else if (msg.method === 'session/set_model' || msg.method === 'session/close') {
        send({ jsonrpc: '2.0', id: msg.id, result: {} });
      } else if (msg.method === 'session/prompt') {
        const sid = msg.params.sessionId;
        const text = (msg.params.prompt || []).map(p => p.text || '').join(' || ');
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: {
            sessionId: sid,
            update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ECHO[' + sid + ']: ' + text } },
          },
        });
        send({ jsonrpc: '2.0', id: msg.id, result: { stopReason: 'end_turn' } });
      }
    });
  `
  const binPath = join(dir, 'fork-mock-agy')
  writeFileSync(binPath, `#!${process.execPath}\n${script}\n`, 'utf8')
  chmodSync(binPath, 0o755)
  return binPath
}

describe('AgyAcpAgentFactory fork support', () => {
  it('uses native session/fork for full-tail forks and seed-replay for mid-conversation forks', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'dsh-agy-fork-'))
    tempDirs.push(dir)
    const mockBin = createForkMockAgy(dir)

    const ctx = new Context()
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(SessionPersistenceJsonl, { root: join(dir, 'sessions') })
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(ApprovalService, { policy: 'ask' })
    await ctx.plugin(AgyAcpAgentFactory, {
      agyBinary: mockBin,
      probeModelsOnStartup: false,
      syncHistoryOnStartup: false,
      bindingsPath: join(dir, 'bindings.json'),
    })

    try {
      const parentId = brandString<SessionId>('session-parent')
      const parent = await ctx.agents.create({
        sessionId: parentId,
        meta: { cwd: dir },
        agentOptions: { provider: AGY_PROVIDER_ID, model: 'gemini-4-neon-high' },
      })

      // Turn 1
      parent.agent.followup(createUserMessage({
        content: [{ type: 'text', text: 'ALPHA_SECRET' }],
        source: { kind: 'user' },
      }))
      await parent.agent.whenIdle()
      const turn1End = [...parent.agent.session.snapshotEvents()].reverse().find(e => e.type === 'turn/end')!

      // Turn 2
      parent.agent.followup(createUserMessage({
        content: [{ type: 'text', text: 'BETA_LATER_TURN' }],
        source: { kind: 'user' },
      }))
      await parent.agent.whenIdle()
      const parentEvents = parent.agent.session.snapshotEvents()
      const turn2End = [...parentEvents].reverse().find(e => e.type === 'turn/end')!

      // 1. Full-tail fork (at Turn 2 end) -> MUST use native `session/fork`!
      const fullForkId = brandString<SessionId>('session-fork-full')
      const fullSeed = buildForkSeed(parentEvents, turn2End.seq)
      const fullFork = await ctx.agents.create({
        sessionId: fullForkId,
        seed: fullSeed,
        inheritedEventCount: SessionLogOffset(turn2End.seq + 1),
        meta: { cwd: dir, isSeeded: true },
        agentOptions: { provider: AGY_PROVIDER_ID, model: 'gemini-4-neon-high' },
      })

      fullFork.agent.followup(createUserMessage({
        content: [{ type: 'text', text: 'Continue from full fork' }],
        source: { kind: 'user' },
      }))
      await fullFork.agent.whenIdle()

      const fullReply = [...fullFork.agent.session.snapshotEvents()]
        .reverse()
        .find(e => e.type === 'assistant/message')
      expect(fullReply?.type).toBe('assistant/message')
      if (fullReply?.type === 'assistant/message') {
        const text = fullReply.data.message.content.map(b => b.type === 'text' ? b.text : '').join('')
        expect(text).toContain('ECHO[acp-forked-from-acp-new-1]: Continue from full fork')
        expect(text).not.toContain('<forked_conversation_history>')
      }

      // 2. Mid-conversation fork (at Turn 1 end, discarding Turn 2!) -> MUST use seed-replay with Turn 1 only!
      const midForkId = brandString<SessionId>('session-fork-mid')
      const midSeed = buildForkSeed(parentEvents, turn1End.seq)
      const midFork = await ctx.agents.create({
        sessionId: midForkId,
        seed: midSeed,
        inheritedEventCount: SessionLogOffset(turn1End.seq + 1),
        meta: { cwd: dir, isSeeded: true },
        agentOptions: { provider: AGY_PROVIDER_ID, model: 'gemini-4-neon-high' },
      })

      midFork.agent.followup(createUserMessage({
        content: [{ type: 'text', text: 'Branch after turn 1' }],
        source: { kind: 'user' },
      }))
      await midFork.agent.whenIdle()

      const midReply = [...midFork.agent.session.snapshotEvents()]
        .reverse()
        .find(e => e.type === 'assistant/message')
      expect(midReply?.type).toBe('assistant/message')
      if (midReply?.type === 'assistant/message') {
        const text = midReply.data.message.content.map(b => b.type === 'text' ? b.text : '').join('')
        expect(text).toContain('ECHO[acp-new-2]:')
        expect(text).toContain('<forked_conversation_history>')
        expect(text).toContain('ALPHA_SECRET')
        expect(text).not.toContain('BETA_LATER_TURN')
      }

      // Second prompt in mid-conversation fork must NOT re-send the preamble!
      midFork.agent.followup(createUserMessage({
        content: [{ type: 'text', text: 'Follow up in mid fork' }],
        source: { kind: 'user' },
      }))
      await midFork.agent.whenIdle()
      const midReply2 = [...midFork.agent.session.snapshotEvents()]
        .reverse()
        .find(e => e.type === 'assistant/message')
      if (midReply2?.type === 'assistant/message') {
        const text = midReply2.data.message.content.map(b => b.type === 'text' ? b.text : '').join('')
        expect(text).toBe('ECHO[acp-new-2]: Follow up in mid fork')
      }

      await fullFork.dispose()
      await midFork.dispose()
      await parent.dispose()

      // Verify BOTH forked sessions pass strict DSH v4 JSONL cold-read validation!
      for (const id of [parentId, fullForkId, midForkId]) {
        const rh = await ctx.sessionPersistence.open(id, 'read')
        const restored = await rh.read()
        await rh.close()
        expect(restored.events.length).toBeGreaterThan(0)
      }
    } finally {
      await ctx.fiber.dispose()
    }
  })
})
