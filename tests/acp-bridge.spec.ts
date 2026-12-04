import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { AgyAcpClient } from '../src/acp-client.js'
import { AGY_PROVIDER_ID, AgyLlmAdapter } from '../src/agy-llm-adapter.js'
import { SessionBindingStore } from '../src/bindings.js'

const tempDirs: string[] = []

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    rmSync(dir, { recursive: true, force: true })
  }
})

describe('SessionBindingStore', () => {
  it('persists and reloads DSH <-> ACP session bindings atomically', () => {
    const dir = mkdtempSync(join(tmpdir(), 'dsh-agy-bindings-'))
    tempDirs.push(dir)
    const filePath = join(dir, 'bindings.json')

    const store1 = new SessionBindingStore(filePath)
    store1.set('session-1', { agySessionId: 'agy-abc', cwd: '/tmp/work', updatedAt: 12345 })

    const store2 = new SessionBindingStore(filePath)
    expect(store2.get('session-1')).toEqual({
      agySessionId: 'agy-abc',
      cwd: '/tmp/work',
      updatedAt: 12345,
    })

    store2.delete('session-1')
    const store3 = new SessionBindingStore(filePath)
    expect(store3.get('session-1')).toBeUndefined()
  })
})

describe('AgyLlmAdapter', () => {
  it('exposes updated ACP models and blocks direct DSH LLM calls', async () => {
    const adapter = new AgyLlmAdapter()
    expect(adapter.providerInfo(AGY_PROVIDER_ID)).toEqual({
      id: 'antigravity',
      name: 'Antigravity (agy)',
    })

    const changed = adapter.updateModels(
      [
        { modelId: 'gemini-4-neon-high', name: 'Gemini 4 Neon (High)' },
        { modelId: 'claude-opus-5-5-high', name: 'Claude Opus 5.5 (High)' },
      ],
      'claude-opus-5-5-high',
    )
    expect(changed).toBe(true)
    expect(adapter.getDefaultModelId()).toBe('claude-opus-5-5-high')

    const models = await adapter.listModels(AGY_PROVIDER_ID)
    expect(models.map(m => m.id)).toEqual(['gemini-4-neon-high', 'claude-opus-5-5-high'])

    const info = await adapter.resolveModel(AGY_PROVIDER_ID, 'gemini-4-neon-high')
    expect(info.name).toBe('Gemini 4 Neon (High)')
    expect(info.inputModalities).toEqual(['text', 'image'])

    await expect(async () => {
      for await (const _chunk of adapter.stream({
        provider: AGY_PROVIDER_ID,
        model: 'gemini-4-neon-high',
        messages: [],
      })) {
        // should throw before yielding
      }
    }).rejects.toThrow(/agy acp/i)
  })
})

describe('AgyAcpClient', () => {
  it('performs JSON-RPC initialize, session/new, streaming updates, permission requests, and prompt', async () => {
    const mockScript = `
      const readline = require('node:readline');
      const rl = readline.createInterface({ input: process.stdin });
      let permChecked = false;
      function send(obj) { process.stdout.write(JSON.stringify(obj) + '\\n'); }
      rl.on('line', (line) => {
        const msg = JSON.parse(line);
        if (msg.method === 'initialize') {
          send({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: 1, agentInfo: { name: 'Mock ACP', version: '1.0' } } });
        } else if (msg.method === 'session/new') {
          send({ jsonrpc: '2.0', id: msg.id, result: { sessionId: 'acp-1', models: { availableModels: [{ modelId: 'm1', name: 'Model 1' }], currentModelId: 'm1' } } });
        } else if (msg.method === 'session/prompt') {
          send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'acp-1', update: { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'thinking...' } } } });
          send({ jsonrpc: '2.0', id: 999, method: 'session/request_permission', params: { sessionId: 'acp-1', toolCall: { toolCallId: 'c1', name: 'run_command', title: 'echo hi' }, options: [{ optionId: 'allow_once', kind: 'allow_once' }, { optionId: 'reject_once', kind: 'reject_once' }] } });
        } else if (msg.id === 999 && msg.result) {
          permChecked = msg.result.outcome && msg.result.outcome.optionId === 'allow_once';
          send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'acp-1', update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: permChecked ? 'ALLOWED' : 'DENIED' } } } });
          send({ jsonrpc: '2.0', id: 3, result: { stopReason: 'end_turn', usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 } } });
        }
      });
    `

    const dir = mkdtempSync(join(tmpdir(), 'dsh-agy-mock-'))
    tempDirs.push(dir)
    const { writeFileSync, chmodSync } = await import('node:fs')
    const fakeBin = join(dir, 'fake-agy')
    writeFileSync(fakeBin, `#!${process.execPath}\n${mockScript}\n`, 'utf8')
    chmodSync(fakeBin, 0o755)

    const acp = new AgyAcpClient({ binary: fakeBin })
    try {
      const init = await acp.ensureStarted()
      expect(init.agentInfo?.name).toBe('Mock ACP')

      const sess = await acp.newSession(dir)
      expect(sess.sessionId).toBe('acp-1')

      const updates: string[] = []
      acp.onSessionUpdate('acp-1', (u) => {
        if (u.sessionUpdate === 'agent_thought_chunk' || u.sessionUpdate === 'agent_message_chunk') {
          updates.push(`${u.sessionUpdate}:${u.content?.text ?? ''}`)
        }
      })

      acp.setPermissionHandler('acp-1', async (req) => {
        expect(req.toolCall?.name).toBe('run_command')
        return { outcome: 'selected', optionId: 'allow_once' }
      })

      const res = await acp.prompt('acp-1', [{ type: 'text', text: 'hi' }])
      expect(res.stopReason).toBe('end_turn')
      expect(res.usage?.totalTokens).toBe(15)
      expect(updates).toEqual(['agent_thought_chunk:thinking...', 'agent_message_chunk:ALLOWED'])
    } finally {
      await acp.dispose()
    }
  })
})
