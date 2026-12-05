/**
 * JSON-RPC 2.0 stdio client for Google Antigravity's `agy acp` server.
 *
 * Manages child-process lifecycle, line-delimited JSON-RPC framing, request
 * correlation, session update notifications, and server-to-client permission
 * requests (`session/request_permission`).
 */

import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { EventEmitter } from 'node:events'

export interface AcpModelInfo {
  readonly modelId: string
  readonly name: string
  readonly description?: string
}

export interface AcpModeInfo {
  readonly id: string
  readonly name: string
  readonly description?: string
}

export interface AcpInitializeResult {
  readonly protocolVersion: number
  readonly agentInfo?: { readonly name: string; readonly version: string }
  readonly agentCapabilities?: Record<string, unknown>
}

export interface AcpListedSession {
  readonly sessionId: string
  readonly cwd?: string
  readonly title?: string
  readonly updatedAt?: string
}

export interface AcpSessionListResult {
  readonly sessions?: readonly AcpListedSession[]
  readonly nextCursor?: string
}

export interface AcpSessionNewResult {
  readonly sessionId: string
  readonly models?: {
    readonly availableModels?: readonly AcpModelInfo[]
    readonly currentModelId?: string
  }
  readonly modes?: {
    readonly currentModeId?: string
    readonly availableModes?: readonly AcpModeInfo[]
  }
}

export interface AcpUsage {
  readonly inputTokens?: number
  readonly outputTokens?: number
  readonly cachedReadTokens?: number
  readonly cachedWriteTokens?: number
  readonly thoughtTokens?: number
  readonly totalTokens?: number
}

export interface AcpPromptResult {
  readonly stopReason?: string
  readonly usage?: AcpUsage
}

export type AcpPromptContentBlock =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly data: string; readonly mimeType: string }

export interface AcpToolCallUpdate {
  readonly sessionUpdate: 'tool_call' | 'tool_call_update'
  readonly toolCallId: string
  readonly name?: string
  readonly title?: string
  readonly kind?: string
  readonly status?: string
  readonly args?: Record<string, unknown>
  readonly rawInput?: unknown
  readonly rawOutput?: unknown
  readonly content?: readonly {
    readonly type?: string
    readonly content?: { readonly type?: string; readonly text?: string }
    readonly text?: string
  }[]
}

export type AcpSessionUpdate =
  | { readonly sessionUpdate: 'user_message_chunk'; readonly content?: { readonly type?: string; readonly text?: string } }
  | { readonly sessionUpdate: 'agent_message_chunk'; readonly content?: { readonly type?: string; readonly text?: string } }
  | { readonly sessionUpdate: 'agent_thought_chunk'; readonly content?: { readonly type?: string; readonly text?: string } }
  | AcpToolCallUpdate
  | { readonly sessionUpdate: 'usage_update'; readonly used?: number; readonly size?: number }
  | { readonly sessionUpdate: 'session_info_update'; readonly title?: string }
  | { readonly sessionUpdate: 'available_commands_update'; readonly availableCommands?: readonly { readonly name: string; readonly description?: string }[] }
  | { readonly sessionUpdate: 'current_mode_update'; readonly currentModeId?: string }
  | { readonly sessionUpdate: string; readonly [key: string]: unknown }

export interface AcpPermissionOption {
  readonly optionId: string
  readonly name?: string
  readonly kind?: 'allow_once' | 'allow_always' | 'reject_once' | 'reject_always' | string
}

export interface AcpPermissionRequestParams {
  readonly sessionId: string
  readonly toolCall?: {
    readonly toolCallId?: string
    readonly name?: string
    readonly title?: string
    readonly kind?: string
    readonly rawInput?: unknown
  }
  readonly options?: readonly AcpPermissionOption[]
}

export type AcpPermissionOutcome =
  | { readonly outcome: 'selected'; readonly optionId: string }
  | { readonly outcome: 'cancelled' }

export interface AcpClientOptions {
  readonly binary: string
  readonly args?: readonly string[]
  readonly cwd?: string
  readonly env?: Record<string, string | undefined>
  readonly logger?: {
    info(message: string): void
    warn(message: string): void
    error(message: string): void
  }
}

interface PendingRequest {
  readonly method: string
  readonly resolve: (value: unknown) => void
  readonly reject: (error: Error) => void
}

interface JsonRpcMessage {
  readonly jsonrpc?: string
  readonly id?: number | string
  readonly method?: string
  readonly params?: unknown
  readonly result?: unknown
  readonly error?: { readonly code?: number; readonly message?: string; readonly data?: unknown }
}

export class AgyAcpClient extends EventEmitter {
  private child: ChildProcessWithoutNullStreams | undefined
  private startPromise: Promise<AcpInitializeResult> | undefined
  private nextId = 1
  private stdoutBuffer = ''
  private readonly pending = new Map<number | string, PendingRequest>()
  private readonly sessionListeners = new Map<string, Set<(update: AcpSessionUpdate) => void>>()
  private readonly permissionHandlers = new Map<string, (params: AcpPermissionRequestParams) => Promise<AcpPermissionOutcome>>()
  private disposed = false

  constructor(private readonly options: AcpClientOptions) {
    super()
  }

  /** Ensure the `agy acp` subprocess is spawned and initialized. */
  async ensureStarted(): Promise<AcpInitializeResult> {
    if (this.disposed) {
      throw new Error('AgyAcpClient has been disposed')
    }
    if (this.startPromise !== undefined) {
      return this.startPromise
    }
    this.startPromise = this.spawnAndInitialize().catch((error: unknown) => {
      this.startPromise = undefined
      throw error
    })
    return this.startPromise
  }

  /** Subscribe to `session/update` notifications for one ACP session id. */
  onSessionUpdate(sessionId: string, listener: (update: AcpSessionUpdate) => void): () => void {
    let set = this.sessionListeners.get(sessionId)
    if (set === undefined) {
      set = new Set()
      this.sessionListeners.set(sessionId, set)
    }
    set.add(listener)
    return () => {
      set.delete(listener)
      if (set.size === 0) this.sessionListeners.delete(sessionId)
    }
  }

  /** Register the permission-request handler for one ACP session id. */
  setPermissionHandler(
    sessionId: string,
    handler: (params: AcpPermissionRequestParams) => Promise<AcpPermissionOutcome>,
  ): () => void {
    this.permissionHandlers.set(sessionId, handler)
    return () => {
      if (this.permissionHandlers.get(sessionId) === handler) {
        this.permissionHandlers.delete(sessionId)
      }
    }
  }

  async listSessions(cursor?: string): Promise<AcpSessionListResult> {
    await this.ensureStarted()
    return await this.request<AcpSessionListResult>('session/list', cursor === undefined ? {} : { cursor })
  }

  async loadSession(
    sessionId: string,
    cwd: string,
    onUpdate?: (update: AcpSessionUpdate) => void,
    mcpServers: readonly unknown[] = [],
  ): Promise<AcpSessionNewResult> {
    await this.ensureStarted()
    const unsubscribe = onUpdate === undefined ? undefined : this.onSessionUpdate(sessionId, onUpdate)
    try {
      const result = await this.request<Partial<AcpSessionNewResult>>('session/load', {
        sessionId,
        cwd,
        mcpServers,
      })
      return { sessionId: result.sessionId ?? sessionId, ...result }
    } finally {
      unsubscribe?.()
    }
  }

  async newSession(cwd: string, mcpServers: readonly unknown[] = []): Promise<AcpSessionNewResult> {
    await this.ensureStarted()
    return await this.request<AcpSessionNewResult>('session/new', { cwd, mcpServers })
  }

  async forkSession(sessionId: string, cwd: string, mcpServers: readonly unknown[] = []): Promise<AcpSessionNewResult> {
    await this.ensureStarted()
    return await this.request<AcpSessionNewResult>('session/fork', { sessionId, cwd, mcpServers })
  }

  async resumeSession(sessionId: string, cwd: string, mcpServers: readonly unknown[] = []): Promise<AcpSessionNewResult> {
    await this.ensureStarted()
    try {
      const result = await this.request<Partial<AcpSessionNewResult>>('session/resume', {
        sessionId,
        cwd,
        mcpServers,
      })
      return { sessionId: result.sessionId ?? sessionId, ...result }
    } catch {
      const result = await this.request<Partial<AcpSessionNewResult>>('session/load', {
        sessionId,
        cwd,
        mcpServers,
      })
      return { sessionId: result.sessionId ?? sessionId, ...result }
    }
  }

  async setModel(sessionId: string, modelId: string): Promise<void> {
    await this.ensureStarted()
    try {
      await this.request('session/set_model', { sessionId, modelId })
    } catch (error: unknown) {
      // Fallback for ACP servers exposing config options instead of unstable set_model
      try {
        await this.request('session/set_config_option', {
          sessionId,
          configId: 'model',
          value: modelId,
        })
      } catch {
        throw error
      }
    }
  }

  async setMode(sessionId: string, modeId: string): Promise<void> {
    await this.ensureStarted()
    await this.request('session/set_mode', { sessionId, modeId })
  }

  async prompt(
    sessionId: string,
    prompt: readonly AcpPromptContentBlock[],
    signal?: AbortSignal,
  ): Promise<AcpPromptResult> {
    await this.ensureStarted()
    if (signal?.aborted) {
      this.cancel(sessionId)
      throw new Error('ACP prompt aborted before dispatch')
    }
    const onAbort = (): void => {
      this.cancel(sessionId)
    }
    signal?.addEventListener('abort', onAbort, { once: true })
    try {
      return await this.request<AcpPromptResult>('session/prompt', { sessionId, prompt })
    } finally {
      signal?.removeEventListener('abort', onAbort)
    }
  }

  cancel(sessionId: string): void {
    if (this.child === undefined || this.child.killed || !this.child.stdin.writable) return
    this.notify('session/cancel', { sessionId })
  }

  async closeSession(sessionId: string): Promise<void> {
    if (this.child === undefined || this.child.killed) return
    try {
      await this.request('session/close', { sessionId })
    } catch {
      // Best-effort cleanup during teardown.
    }
  }

  async dispose(): Promise<void> {
    if (this.disposed) return
    this.disposed = true
    const child = this.child
    this.child = undefined
    this.startPromise = undefined
    this.rejectAllPending(new Error('AgyAcpClient disposed'))
    if (child === undefined) return
    try {
      child.stdin.end()
    } catch {
      // Ignore stdin close errors during shutdown.
    }
    await new Promise<void>((resolve) => {
      if (child.exitCode !== null || child.signalCode !== null) {
        resolve()
        return
      }
      const timer = setTimeout(() => {
        try {
          child.kill('SIGKILL')
        } catch {
          // Process already exited.
        }
        resolve()
      }, 3000)
      child.once('exit', () => {
        clearTimeout(timer)
        resolve()
      })
      try {
        child.kill('SIGTERM')
      } catch {
        clearTimeout(timer)
        resolve()
      }
    })
  }

  private async spawnAndInitialize(): Promise<AcpInitializeResult> {
    const args = ['acp', ...(this.options.args ?? [])]
    const child = spawn(this.options.binary, args, {
      cwd: this.options.cwd ?? process.cwd(),
      env: { ...process.env, ...this.options.env },
      stdio: ['pipe', 'pipe', 'pipe'],
    })
    this.child = child
    this.stdoutBuffer = ''

    child.stdout.setEncoding('utf8')
    child.stdout.on('data', (chunk: string) => {
      this.handleStdoutChunk(chunk)
    })

    child.stderr.setEncoding('utf8')
    child.stderr.on('data', (chunk: string) => {
      const trimmed = chunk.trim()
      if (trimmed.length > 0) {
        this.options.logger?.warn(`[agy-acp stderr] ${trimmed}`)
      }
    })

    child.on('error', (error: Error) => {
      this.options.logger?.error(`[agy-acp] process error: ${error.message}`)
      if (this.child === child) {
        this.child = undefined
        this.startPromise = undefined
      }
      this.rejectAllPending(new Error(`agy acp process failed: ${error.message}`, { cause: error }))
    })

    child.on('exit', (code, signal) => {
      if (this.child === child) {
        this.child = undefined
        this.startPromise = undefined
      }
      if (!this.disposed) {
        this.rejectAllPending(
          new Error(`agy acp exited unexpectedly (code=${String(code)}, signal=${String(signal)})`),
        )
      }
    })

    return await this.request<AcpInitializeResult>('initialize', {
      protocolVersion: 1,
      clientCapabilities: {},
      clientInfo: { name: 'dsh-agy-web', version: '0.1.0' },
    })
  }

  private handleStdoutChunk(chunk: string): void {
    this.stdoutBuffer += chunk
    let newlineIndex = this.stdoutBuffer.indexOf('\n')
    while (newlineIndex >= 0) {
      const line = this.stdoutBuffer.slice(0, newlineIndex).trim()
      this.stdoutBuffer = this.stdoutBuffer.slice(newlineIndex + 1)
      if (line.length > 0) {
        this.handleLine(line)
      }
      newlineIndex = this.stdoutBuffer.indexOf('\n')
    }
  }

  private handleLine(line: string): void {
    let msg: JsonRpcMessage
    try {
      msg = JSON.parse(line) as JsonRpcMessage
    } catch {
      this.options.logger?.warn(`[agy-acp] ignoring non-JSON stdout line: ${line.slice(0, 200)}`)
      return
    }

    // Response to one of our outgoing requests
    if (msg.id !== undefined && msg.method === undefined) {
      const entry = this.pending.get(msg.id)
      if (entry === undefined) return
      this.pending.delete(msg.id)
      if (msg.error !== undefined) {
        const errMsg = msg.error.message ?? `ACP error ${String(msg.error.code ?? 'unknown')}`
        entry.reject(new Error(`${entry.method}: ${errMsg}`))
      } else {
        entry.resolve(msg.result)
      }
      return
    }

    // Incoming server-to-client request (e.g. session/request_permission)
    if (msg.id !== undefined && msg.method !== undefined) {
      void this.handleServerRequest(msg.id, msg.method, msg.params)
      return
    }

    // Incoming server-to-client notification (e.g. session/update)
    if (msg.method === 'session/update' && typeof msg.params === 'object' && msg.params !== null) {
      const params = msg.params as { sessionId?: unknown; update?: unknown }
      if (typeof params.sessionId === 'string' && typeof params.update === 'object' && params.update !== null) {
        const update = params.update as AcpSessionUpdate
        const listeners = this.sessionListeners.get(params.sessionId)
        if (listeners !== undefined) {
          for (const listener of listeners) {
            try {
              listener(update)
            } catch (error: unknown) {
              this.options.logger?.warn(`[agy-acp] session update listener error: ${String(error)}`)
            }
          }
        }
        this.emit('session/update', params.sessionId, update)
      }
    }
  }

  private async handleServerRequest(id: number | string, method: string, params: unknown): Promise<void> {
    if (method === 'session/request_permission' && typeof params === 'object' && params !== null) {
      const req = params as AcpPermissionRequestParams
      const handler = this.permissionHandlers.get(req.sessionId)
      try {
        const outcome: AcpPermissionOutcome = handler !== undefined
          ? await handler(req)
          : { outcome: 'cancelled' }
        this.writeJson({ jsonrpc: '2.0', id, result: { outcome } })
      } catch (error: unknown) {
        this.options.logger?.warn(`[agy-acp] permission handler failed: ${String(error)}`)
        this.writeJson({ jsonrpc: '2.0', id, result: { outcome: { outcome: 'cancelled' } } })
      }
      return
    }

    this.writeJson({
      jsonrpc: '2.0',
      id,
      error: { code: -32601, message: `Method not supported by dsh-agy-web client: ${method}` },
    })
  }

  private request<T>(method: string, params: unknown): Promise<T> {
    const id = this.nextId++
    return new Promise<T>((resolve, reject) => {
      if (this.child === undefined || !this.child.stdin.writable) {
        reject(new Error(`Cannot send ${method}: agy acp process is not running`))
        return
      }
      this.pending.set(id, {
        method,
        resolve: resolve as (value: unknown) => void,
        reject,
      })
      try {
        this.writeJson({ jsonrpc: '2.0', id, method, params })
      } catch (error: unknown) {
        this.pending.delete(id)
        reject(error instanceof Error ? error : new Error(String(error)))
      }
    })
  }

  private notify(method: string, params: unknown): void {
    this.writeJson({ jsonrpc: '2.0', method, params })
  }

  private writeJson(payload: unknown): void {
    if (this.child === undefined || !this.child.stdin.writable) {
      throw new Error('agy acp stdin is not writable')
    }
    this.child.stdin.write(`${JSON.stringify(payload)}\n`)
  }

  private rejectAllPending(error: Error): void {
    for (const entry of this.pending.values()) {
      entry.reject(error)
    }
    this.pending.clear()
  }
}
