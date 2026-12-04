/**
 * Full Cordis host-plane integration test verifying that `AgyAcpAgentFactory`
 * satisfies DeepSeek Harness's real `AgentRegistry`, `SessionStore`,
 * `SessionProjectionRegistry`, `LlmRuntime`, and `ApprovalService` contracts
 * end-to-end without mounting `@deepseek-ai/dsh-agent-loop` or any DSH prompt.
 */

import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import AgentRegistry from '@deepseek-ai/dsh-agent'
import { brandString } from '@deepseek-ai/dsh-brand'
import LlmRuntime, { createUserMessage } from '@deepseek-ai/dsh-llm'
import SessionStore, { type SessionId } from '@deepseek-ai/dsh-session'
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

function createMockAgyBinary(dir: string): string {
  const script = `
    const readline = require('node:readline');
    const rl = readline.createInterface({ input: process.stdin });
    function send(obj) { process.stdout.write(JSON.stringify(obj) + '\\n'); }
    let pendingPromptId = null;
    rl.on('line', (line) => {
      const msg = JSON.parse(line);
      if (msg.method === 'initialize') {
        send({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: 1, agentInfo: { name: 'Mock AGY ACP', version: '1.0.0' } } });
      } else if (msg.method === 'session/new') {
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: {
            sessionId: 'agy-sess-1',
            models: {
              availableModels: [
                { modelId: 'gemini-4-neon-high', name: 'Gemini 4 Neon (High)' },
                { modelId: 'claude-opus-5-5-high', name: 'Claude Opus 5.5 (High)' },
              ],
              currentModelId: 'gemini-4-neon-high',
            },
          },
        });
      } else if (msg.method === 'session/set_model') {
        send({ jsonrpc: '2.0', id: msg.id, result: {} });
      } else if (msg.method === 'session/close') {
        send({ jsonrpc: '2.0', id: msg.id, result: {} });
      } else if (msg.method === 'session/prompt') {
        pendingPromptId = msg.id;
        send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'agy-sess-1', update: { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Planning step.' } } } });
        send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'agy-sess-1', update: { sessionUpdate: 'tool_call', toolCallId: 'call_1', name: 'run_command', title: 'echo ok', rawInput: { cmd: 'echo ok' }, status: 'in_progress' } } });
        send({ jsonrpc: '2.0', id: 777, method: 'session/request_permission', params: { sessionId: 'agy-sess-1', toolCall: { toolCallId: 'call_1', name: 'run_command', title: 'echo ok' }, options: [{ optionId: 'allow_once', kind: 'allow_once' }, { optionId: 'reject_once', kind: 'reject_once' }] } });
      } else if (msg.id === 777 && msg.result) {
        const granted = msg.result.outcome && msg.result.outcome.optionId === 'allow_once';
        send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'agy-sess-1', update: { sessionUpdate: 'tool_call_update', toolCallId: 'call_1', name: 'run_command', status: granted ? 'completed' : 'failed', content: [{ type: 'content', content: { type: 'text', text: granted ? 'ok\\n' : 'denied' } }] } } });
        send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'agy-sess-1', update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: granted ? 'Done: ok' : 'Blocked' } } } });
        send({ jsonrpc: '2.0', id: pendingPromptId, result: { stopReason: 'end_turn', usage: { inputTokens: 100, outputTokens: 20, totalTokens: 120 } } });
      }
    });
  `
  const binPath = join(dir, 'mock-agy')
  writeFileSync(binPath, `#!${process.execPath}\n${script}\n`, 'utf8')
  chmodSync(binPath, 0o755)
  return binPath
}

describe('AgyAcpAgentFactory Cordis integration', () => {
  it('runs a full DSH agent turn through agy acp with streaming, tool calls, and approval cards', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'dsh-agy-int-'))
    tempDirs.push(dir)
    const mockBin = createMockAgyBinary(dir)
    const bindingsPath = join(dir, 'bindings.json')

    const ctx = new Context()
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(ApprovalService, { policy: 'ask' })
    await ctx.plugin(AgyAcpAgentFactory, {
      agyBinary: mockBin,
      probeModelsOnStartup: true,
      bindingsPath,
    })

    try {
      // Wait briefly for startup model probe to update catalog
      await new Promise(resolve => setTimeout(resolve, 150))

      const models = await ctx.llm.listModels(AGY_PROVIDER_ID)
      expect(models.map(m => m.id)).toContain('gemini-4-neon-high')
      expect(models.map(m => m.id)).toContain('claude-opus-5-5-high')

      // Register a UI approval answerer simulating DSH's ui-approval click
      const approvalRequests: string[] = []
      ctx.on('approval/request', async (req) => {
        approvalRequests.push(req.toolName)
        return 'allowed-once'
      })

      const streamFrames: string[] = []
      ctx.on('agent/assistant-stream', ({ frame }) => {
        streamFrames.push(frame.type)
      })

      const handle = await ctx.agents.create({
        sessionId: brandString<SessionId>('session-test-1'),
        meta: { cwd: dir },
        agentOptions: { provider: AGY_PROVIDER_ID, model: 'gemini-4-neon-high' },
      })

      handle.agent.followup(createUserMessage({
        content: [{ type: 'text', text: 'Run echo ok' }],
        source: { kind: 'user' },
      }))

      await handle.agent.whenIdle()

      expect(approvalRequests).toEqual(['run_command'])
      expect(streamFrames).toContain('start')
      expect(streamFrames).toContain('chunk')
      expect(streamFrames).toContain('end')

      const events = handle.agent.session.snapshotEvents()
      const types = events.map(e => e.type)
      expect(types).toContain('turn/start')
      expect(types).toContain('user/message')
      expect(types).toContain('tool/call')
      expect(types).toContain('approval/asked')
      expect(types).toContain('approval/decided')
      expect(types).toContain('tool/result')
      expect(types).toContain('assistant/message')
      expect(types).toContain('turn/end')

      // Verify zero DSH system prompts were injected
      expect(types).not.toContain('system/message')

      const lastAssistant = [...events].reverse().find(e => e.type === 'assistant/message')
      expect(lastAssistant?.type).toBe('assistant/message')
      if (lastAssistant?.type === 'assistant/message') {
        expect(lastAssistant.data.message.content).toEqual([{ type: 'text', text: 'Done: ok' }])
        expect(lastAssistant.data.usage?.totalTokens).toBe(120)
      }

      await handle.dispose()
    } finally {
      await ctx.fiber.dispose()
    }
  })

  it('handles interleaved parallel tools and unsolicited post-turn background wakeups cleanly (V4 valid)', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'dsh-agy-bg-int-'))
    tempDirs.push(dir)

    const bgScript = `
      const readline = require('node:readline');
      const rl = readline.createInterface({ input: process.stdin });
      function send(obj) { process.stdout.write(JSON.stringify(obj) + '\\n'); }
      rl.on('line', (line) => {
        const msg = JSON.parse(line);
        if (msg.method === 'initialize') {
          send({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: 1, agentInfo: { name: 'BG Mock', version: '1.0' } } });
        } else if (msg.method === 'session/new') {
          send({ jsonrpc: '2.0', id: msg.id, result: { sessionId: 'bg-sess-1', models: { availableModels: [{ modelId: 'gemini-4-neon-high', name: 'Gemini 4 Neon (High)' }], currentModelId: 'gemini-4-neon-high' } } });
        } else if (msg.method === 'session/set_model' || msg.method === 'session/close') {
          send({ jsonrpc: '2.0', id: msg.id, result: {} });
        } else if (msg.method === 'session/prompt') {
          // Interleaved parallel tools: A starts, B starts, A finishes, early prose arrives while B is still running, B finishes!
          send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'bg-sess-1', update: { sessionUpdate: 'tool_call', toolCallId: 'tool_A', name: 'run_command', status: 'in_progress', rawInput: { cmd: 'a' } } } });
          send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'bg-sess-1', update: { sessionUpdate: 'tool_call', toolCallId: 'tool_B', name: 'run_command', status: 'in_progress', rawInput: { cmd: 'b' } } } });
          send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'bg-sess-1', update: { sessionUpdate: 'tool_call_update', toolCallId: 'tool_A', name: 'run_command', status: 'completed', content: [{ type: 'content', content: { type: 'text', text: 'A_OK' } }] } } });
          // Interleaved text arriving while tool_B is still running — must be deferred to step 2!
          send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'bg-sess-1', update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Both tools finished.' } } } });
          send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'bg-sess-1', update: { sessionUpdate: 'tool_call_update', toolCallId: 'tool_B', name: 'run_command', status: 'completed', content: [{ type: 'content', content: { type: 'text', text: 'B_OK' } }] } } });
          send({ jsonrpc: '2.0', id: msg.id, result: { stopReason: 'end_turn' } });
          // 50ms AFTER session/prompt returned, push an unsolicited background task wakeup!
          setTimeout(() => {
            send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'bg-sess-1', update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Async background wakeup arrived!' } } } });
          }, 50);
        }
      });
    `
    const binPath = join(dir, 'mock-bg-agy')
    writeFileSync(binPath, `#!${process.execPath}\n${bgScript}\n`, 'utf8')
    chmodSync(binPath, 0o755)

    const ctx = new Context()
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(SessionPersistenceJsonl, { root: join(dir, 'sessions') })
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(ApprovalService, { policy: 'ask' })
    await ctx.plugin(AgyAcpAgentFactory, {
      agyBinary: binPath,
      probeModelsOnStartup: false,
      syncHistoryOnStartup: false,
      bindingsPath: join(dir, 'bindings.json'),
    })

    try {
      const id = brandString<SessionId>('session-bg-test')
      const handle = await ctx.agents.create({
        sessionId: id,
        meta: { cwd: dir },
        agentOptions: { provider: AGY_PROVIDER_ID, model: 'gemini-4-neon-high' },
      })

      handle.agent.followup(createUserMessage({
        content: [{ type: 'text', text: 'Run parallel tasks' }],
        source: { kind: 'user' },
      }))

      await handle.agent.whenIdle()
      // Wait for the unsolicited post-turn background wakeup + 2s quiescence close
      await new Promise(resolve => setTimeout(resolve, 2300))

      const events = handle.agent.session.snapshotEvents()
      const texts = events
        .filter(e => e.type === 'assistant/message')
        .flatMap(e => e.data.message.content.filter(b => b.type === 'text').map(b => b.text))

      expect(texts).toContain('Both tools finished.')
      expect(texts).toContain('Async background wakeup arrived!')
      expect(events.filter(e => e.type === 'tool/call')).toHaveLength(2)
      expect(events.filter(e => e.type === 'tool/result')).toHaveLength(2)

      await handle.dispose()

      // Verify persisted session passes strict DSH V4 cold-read validation!
      const readHandle = await ctx.sessionPersistence.open(id, 'read')
      const restored = await readHandle.read()
      await readHandle.close()
      expect(restored.events.length).toBeGreaterThan(0)
    } finally {
      await ctx.fiber.dispose()
    }
  })
})
