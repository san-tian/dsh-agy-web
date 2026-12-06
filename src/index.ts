/**
 * Cordis plugin (`dsh-agent-agy-acp`) replacing `@deepseek-ai/dsh-agent-loop`
 * with Google Antigravity's native `agy acp` harness.
 */

import { Context, Service } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import {
  modelSelectionProjectionDefinition,
  type AgentFactory,
  type AgentHandle,
  type AgentOptions,
  type AgentSetup,
  type CreateAgentOptions,
  type ModelSelectionProjectionState,
  type ResumeAgentOptions,
  type SessionStartSource,
} from '@deepseek-ai/dsh-agent'
import { errorChain } from '@deepseek-ai/dsh-llm'
import {
  interruptedTurnClosers,
  SessionLogOffset,
  SessionPreparation,
  type Session,
  type SessionId,
} from '@deepseek-ai/dsh-session'
import type { SessionHandle, SessionPersistence } from '@deepseek-ai/dsh-session-persistence'
import type { ProjectionHandle } from '@deepseek-ai/dsh-session-projection'
import { AgyAcpClient, type AcpModelInfo } from './acp-client.js'
import { AgyAcpAgent } from './agy-agent.js'
import { AGY_PROVIDER_ID, AgyLlmAdapter } from './agy-llm-adapter.js'
import { SessionBindingStore } from './bindings.js'
import { extractFirstUserMsgId, resolveNativeForkParent } from './fork.js'
import { createAgySyncTracker, syncAgyHistory } from './history-sync.js'
import { inboxProjectionDefinition, type InboxProjectionState } from './inbox.js'

export { AgyAcpClient } from './acp-client.js'
export { AgyAcpAgent } from './agy-agent.js'
export { AGY_PROVIDER_ID, AgyLlmAdapter } from './agy-llm-adapter.js'
export { SessionBindingStore } from './bindings.js'
export { resolveNativeForkParent } from './fork.js'
export { replayUpdatesToSession, syncAgyHistory } from './history-sync.js'

export interface Config {
  /** Path or command name for the `agy` CLI binary. */
  agyBinary: string
  /** Extra CLI flags passed to `agy acp ...`. */
  agyArgs: string[]
  /** Pass `--sandbox` to `agy acp`. */
  sandbox: boolean
  /** Pass `--dangerously-skip-permissions` to `agy acp`. */
  dangerouslySkipPermissions: boolean
  /** Pass `--process-per-session` to `agy acp`. */
  processPerSession: boolean
  /** Probe available models at startup so the Web UI picker populates immediately. */
  probeModelsOnStartup: boolean
  /** Import existing `agy` conversations into DSH's sidebar at startup. */
  syncHistoryOnStartup: boolean
  /** Maximum number of recent `agy` conversations to import at startup. */
  syncHistoryLimit: number
  /** Interval in ms to poll `agy` for newly created/updated conversations (0 disables polling). */
  syncHistoryIntervalMs: number
  /** Optional explicit path for the DSH<->ACP session binding sidecar file. */
  bindingsPath?: string
}

interface StoredSession {
  readonly handle: SessionHandle
  storedCount: number
}

interface AgentInitOptions {
  readonly session: Session
  readonly agentOptions: AgentOptions
  readonly source: SessionStartSource
  readonly stored?: StoredSession
  readonly setup?: AgentSetup
  readonly signal?: AbortSignal
}

declare module '@deepseek-ai/cordis' {
  interface Context {
    agyAcp: AgyAcpAgentFactory
  }
}

export class AgyAcpAgentFactory extends Service implements AgentFactory {
  static inject = ['agents', 'sessions', 'llm', 'sessionProjections']

  static Config: z<Partial<Config>, Config> = z.object({
    agyBinary: z.string().default('agy'),
    agyArgs: z.array(z.string()).default([]),
    sandbox: z.boolean().default(false),
    dangerouslySkipPermissions: z.boolean().default(false),
    processPerSession: z.boolean().default(false),
    probeModelsOnStartup: z.boolean().default(true),
    syncHistoryOnStartup: z.boolean().default(true),
    syncHistoryLimit: z.number().step(1).min(0).default(100),
    syncHistoryIntervalMs: z.number().step(1).min(0).default(15_000),
    bindingsPath: z.string(),
  }) as z<Partial<Config>, Config>

  readonly config: Config
  private readonly runtime: { ctx: Context }
  private readonly llmAdapter = new AgyLlmAdapter()
  private readonly bindings: SessionBindingStore
  private readonly acpArgs: string[]
  private readonly client: AgyAcpClient
  private readonly syncTracker = createAgySyncTracker()
  private readonly teardownAbort = new AbortController()
  private readonly liveAgents = new Set<() => Promise<void>>()
  private readonly liveAgentMap = new Map<SessionId, AgyAcpAgent>()
  private modelProjectionHandle!: ProjectionHandle<ModelSelectionProjectionState>
  private inboxProjectionHandle!: ProjectionHandle<InboxProjectionState>
  private historySyncInFlight: Promise<void> | undefined
  private historySyncTimer: ReturnType<typeof setInterval> | undefined
  private accepting = true

  constructor(ctx: Context, config: Config) {
    super(ctx, 'agyAcp')
    this.config = AgyAcpAgentFactory.Config(config)
    this.runtime = { ctx }
    this.bindings = new SessionBindingStore(this.config.bindingsPath)

    const acpArgs: string[] = [...this.config.agyArgs]
    if (this.config.sandbox) acpArgs.push('--sandbox')
    if (this.config.dangerouslySkipPermissions) acpArgs.push('--dangerously-skip-permissions')
    if (this.config.processPerSession) acpArgs.push('--process-per-session')

    this.acpArgs = acpArgs
    this.client = new AgyAcpClient({
      binary: this.config.agyBinary,
      args: this.acpArgs,
      logger: ctx.logger,
    })
  }

  protected async [Service.init](): Promise<void> {
    const ctx = this.runtime.ctx
    ctx.effect(() => () => this.disposeAll(), 'agyAcp.lifecycle()')

    this.modelProjectionHandle = await ctx.sessionProjections.register(modelSelectionProjectionDefinition)
    this.inboxProjectionHandle = await ctx.sessionProjections.register(inboxProjectionDefinition)

    ctx.effect(() => ctx.llm.registerAdapter([AGY_PROVIDER_ID], this.llmAdapter), 'agyAcp.registerLlmAdapter()')
    ctx.effect(() => ctx.agents.setFactory(this), 'agyAcp.setFactory()')

    const willSyncHistory = this.config.syncHistoryOnStartup && this.config.syncHistoryLimit > 0
    let historySyncTriggered = false
    if (willSyncHistory) {
      ctx.inject(['sessionPersistence', 'workspaceRegistry', 'sessionProjectionCache'], () => {
        if (historySyncTriggered) return
        historySyncTriggered = true
        void this.triggerHistorySync(true)
        if (this.config.syncHistoryIntervalMs > 0) {
          const timer = setInterval(() => {
            if (!this.isActive()) return
            void this.triggerHistorySync(false)
          }, this.config.syncHistoryIntervalMs)
          timer.unref()
          this.historySyncTimer = timer
        }
      })
    }

    if (this.config.probeModelsOnStartup) {
      if (!willSyncHistory) {
        void this.probeModels().catch((error: unknown) => {
          ctx.logger.warn(`[agy-acp] startup model probe failed (will retry on first session): ${errorChain(error)}`)
        })
      } else {
        // Defer briefly so full DSH runtimes (which mount persistence/workspace)
        // discover models during startup history sync without creating an empty
        // probe session, while minimal runtimes still populate the catalog.
        const probeTimer = setTimeout(() => {
          if (historySyncTriggered || !this.isActive()) return
          void this.probeModels().catch((error: unknown) => {
            ctx.logger.warn(`[agy-acp] startup model probe failed (will retry on first session): ${errorChain(error)}`)
          })
        }, 25)
        probeTimer.unref()
      }
    }
  }

  private triggerHistorySync(isStartup: boolean): Promise<void> {
    if (this.historySyncInFlight !== undefined) return this.historySyncInFlight
    this.historySyncInFlight = this.runHistorySync(isStartup)
      .catch((error: unknown) => {
        this.runtime.ctx.logger.warn(`[agy-acp] history sync failed: ${errorChain(error)}`)
      })
      .finally(() => {
        this.historySyncInFlight = undefined
      })
    return this.historySyncInFlight
  }

  private async runHistorySync(isStartup: boolean): Promise<void> {
    const ctx = this.runtime.ctx
    if (!this.isActive()) return
    const result = await syncAgyHistory(ctx, {
      createSyncClient: () => new AgyAcpClient({
        binary: this.config.agyBinary,
        args: this.acpArgs,
        logger: ctx.logger,
      }),
      tracker: this.syncTracker,
      forceFullScan: isStartup,
      bindings: this.bindings,
      limit: this.config.syncHistoryLimit,
      discoverModels: isStartup && this.config.probeModelsOnStartup,
      getLiveIngestor: id => this.liveAgentMap.get(id),
      onModelsDiscovered: (models, currentModelId) => this.handleModelsDiscovered(models, currentModelId),
    })
    if (result.imported > 0 || result.refreshed > 0) {
      ctx.logger.info(
        `[agy-acp] synced agy sessions: imported=${result.imported}, refreshed=${result.refreshed}, skipped=${result.skipped}, listed=${result.listed}`,
      )
    }
    if (isStartup && this.config.probeModelsOnStartup && !result.modelsDiscovered && this.isActive()) {
      await this.probeModels().catch((error: unknown) => {
        ctx.logger.warn(`[agy-acp] startup model probe failed (will retry on first session): ${errorChain(error)}`)
      })
    }
  }

  private handleModelsDiscovered(models: readonly AcpModelInfo[], currentModelId?: string): void {
    const changed = this.llmAdapter.updateModels(models, currentModelId)
    if (changed) {
      this.runtime.ctx.emit('llm/models-updated', AGY_PROVIDER_ID)
    }
    const defaults = this.runtime.ctx.get('agentDefaultModel')
    if (defaults !== undefined && currentModelId !== undefined && currentModelId.length > 0) {
      const current = defaults.currentSelection()
      if (current.provider !== AGY_PROVIDER_ID) {
        void defaults.saveSelection({ provider: AGY_PROVIDER_ID, model: currentModelId }).catch(() => {})
      }
    }
  }

  private async probeModels(): Promise<void> {
    const created = await this.client.newSession(process.cwd(), [])
    if (created.models?.availableModels !== undefined) {
      this.handleModelsDiscovered(created.models.availableModels, created.models.currentModelId)
    }
    await this.client.closeSession(created.sessionId)
  }

  private async disposeAll(): Promise<void> {
    this.accepting = false
    if (this.historySyncTimer !== undefined) {
      clearInterval(this.historySyncTimer)
      this.historySyncTimer = undefined
    }
    this.teardownAbort.abort(new Error('agy-acp agent factory is not active'))
    await Promise.allSettled([...this.liveAgents].map(dispose => dispose()))
    await this.client.dispose()
  }

  private isActive(): boolean {
    return this.accepting && this.runtime.ctx.fiber.uid !== null
  }

  async createAgent(ownerCtx: Context, options: CreateAgentOptions): Promise<AgentHandle> {
    if (options.meta?.isSeeded && options.seed !== undefined && options.seed.length > 0) {
      const resolution = await resolveNativeForkParent(this.runtime.ctx, this.bindings, {
        childSessionId: options.sessionId,
        seed: options.seed,
        inheritedEventCount: options.inheritedEventCount,
        parentSession: options.meta.parentSession,
        cwd: options.meta.cwd,
      })
      if (!resolution.ok) {
        throw new Error(resolution.reason)
      }

      const cwd = options.meta.cwd ?? process.cwd()
      const forked = await this.client.forkSession(resolution.parentAgySessionId, cwd, [])
      const firstUserMsgId = extractFirstUserMsgId(options.seed)
      this.bindings.set(options.sessionId, {
        agySessionId: forked.sessionId,
        cwd,
        updatedAt: Date.now(),
        ...(firstUserMsgId === undefined ? {} : { firstUserMsgId }),
      })
      if (forked.models?.availableModels !== undefined) {
        this.handleModelsDiscovered(forked.models.availableModels, forked.models.currentModelId)
      }
      // Close the idle ACP handle until the user actually prompts in the fork;
      // ensureAcpSession() will resume it cleanly on first prompt.
      await this.client.closeSession(forked.sessionId)
    }

    using preparation = SessionPreparation.create(this.runtime.ctx.sessions.prepare(options.sessionId, {
      ...(options.seed === undefined ? {} : { seed: options.seed }),
      ...(options.meta === undefined ? {} : { meta: options.meta }),
      ...(options.inheritedEventCount === undefined ? {} : { inheritedEventCount: options.inheritedEventCount }),
    }))
    const stored = await this.createStoredSession(preparation.session, options.signal)
    return await this.initializeAgent(ownerCtx, {
      session: preparation.session,
      stored,
      agentOptions: options.agentOptions ?? {},
      setup: options.setup,
      signal: options.signal,
      source: 'startup',
    })
  }

  async resume(ownerCtx: Context, options: ResumeAgentOptions): Promise<AgentHandle> {
    const persistence = this.runtime.ctx.get('sessionPersistence')
    if (persistence === undefined) {
      throw new Error('cannot resume: session persistence is not configured')
    }
    return await this.resumeWith(ownerCtx, persistence, options)
  }

  private async resumeWith(
    ownerCtx: Context,
    persistence: SessionPersistence,
    options: ResumeAgentOptions,
  ): Promise<AgentHandle> {
    const id = options.resumeSessionId
    const handle = await persistence.open(id, 'write', {
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    })
    let preparation: SessionPreparation | undefined
    try {
      const restored = await handle.read(
        0,
        undefined,
        options.signal === undefined ? undefined : { signal: options.signal },
      )
      const closers = interruptedTurnClosers(restored.events)
      const seed = [...restored.events, ...closers]
      preparation = SessionPreparation.create(this.runtime.ctx.sessions.prepare(id, {
        seed,
        meta: handle.header,
        inheritedEventCount: handle.inheritedEventCount,
        eventState: restored.eventState,
      }))
      const stored: StoredSession = { handle, storedCount: restored.events.length }
      return await this.initializeAgent(ownerCtx, {
        session: preparation.session,
        stored,
        agentOptions: options.agentOptions ?? {},
        setup: options.setup,
        signal: options.signal,
        source: 'resume',
      })
    } catch (error: unknown) {
      preparation?.[Symbol.dispose]()
      await handle.close().catch(() => {})
      throw error
    }
  }

  private async createStoredSession(
    session: Session,
    signal?: AbortSignal,
  ): Promise<StoredSession | undefined> {
    const persistence = this.runtime.ctx.get('sessionPersistence')
    if (persistence === undefined) return undefined
    const handle = await persistence.create(session.header, {
      ...(session.header.isSeeded ? { inheritedEventCount: session.inheritedEventCount } : {}),
      ...(signal === undefined ? {} : { signal }),
    })
    return { handle, storedCount: 0 }
  }

  private async appendUnstoredSuffix(stored: StoredSession | undefined, session: Session): Promise<void> {
    if (stored === undefined) return
    const suffix = session.snapshotEvents(SessionLogOffset(stored.storedCount))
    if (suffix.length > 0) await stored.handle.append(suffix)
    stored.storedCount += suffix.length
  }

  private async initializeAgent(
    ownerCtx: Context,
    options: AgentInitOptions,
  ): Promise<AgentHandle> {
    const { session, agentOptions, source, stored, setup, signal: callerSignal } = options
    const id = session.id
    const hostCtx = this.runtime.ctx

    if (!this.isActive()) throw new Error('agy-acp agent factory is not active')
    ownerCtx.fiber.assertActive()
    callerSignal?.throwIfAborted()

    const abort = new AbortController()
    const onCallerAbort = (): void => { abort.abort(callerSignal?.reason ?? new Error(`agent "${id}" creation aborted`)) }
    const onFactoryTeardown = (): void => { abort.abort(this.teardownAbort.signal.reason) }
    callerSignal?.addEventListener('abort', onCallerAbort, { once: true })
    this.teardownAbort.signal.addEventListener('abort', onFactoryTeardown, { once: true })

    const lastTurn = hostCtx.agents.turnBoundaryOf(session).lastTurn
    const projections = {
      modelSelection: this.modelProjectionHandle.readerFor(session),
      inbox: this.inboxProjectionHandle.readerFor(session),
    }

    const agent = new AgyAcpAgent(
      hostCtx,
      id,
      agentOptions,
      session,
      projections,
      lastTurn,
      abort.signal,
      {
        client: this.client,
        llmAdapter: this.llmAdapter,
        bindings: this.bindings,
        onModelsDiscovered: (models, currentModelId) => this.handleModelsDiscovered(models, currentModelId),
      },
    )

    let detachSession: (() => void) | undefined
    let detachAgent: (() => void) | undefined
    let disposing: Promise<void> | undefined
    let ready = false

    const teardown = (): Promise<void> => (disposing ??= (async () => {
      abort.abort(new Error(`agent "${id}" lifecycle disposed`))
      callerSignal?.removeEventListener('abort', onCallerAbort)
      this.teardownAbort.signal.removeEventListener('abort', onFactoryTeardown)
      try {
        agent.cancel({ kind: 'disposed' }, { keepInbox: !ready })
        await agent.whenIdle()
      } finally {
        agent.disposeAcpListeners()
        if (this.liveAgentMap.get(id) === agent) this.liveAgentMap.delete(id)
        await agent.scope.dispose().catch(() => {})
        await stored?.handle.close().catch(() => {})
        detachAgent?.()
        detachSession?.()
        this.liveAgents.delete(dispose)
      }
    })())

    let unfollowOwner: (() => Promise<void> | void) | undefined
    const dispose = async (): Promise<void> => {
      try {
        await teardown()
      } finally {
        await unfollowOwner?.()
      }
    }

    this.liveAgents.add(dispose)
    unfollowOwner = ownerCtx.effect(() => () => teardown(), `agyAcp.lifecycle(${id})`)

    try {
      return await agent.runMaintenance(async () => {
        abort.signal.throwIfAborted()
        await this.appendUnstoredSuffix(stored, session)
        abort.signal.throwIfAborted()
        detachSession = agent.ctx.sessions.enter(session)
        agent.ctx.sessions.announce(session)
        abort.signal.throwIfAborted()
        agent.inbox.restoreInterrupted()
        abort.signal.throwIfAborted()
        const commit = await setup?.(agent.ctx, agent)
        abort.signal.throwIfAborted()
        commit?.commit()
        abort.signal.throwIfAborted()
        detachAgent = hostCtx.agents.enter(agent)
        this.liveAgentMap.set(id, agent)
        await hostCtx.agents.announce(agent, source, abort.signal)
        abort.signal.throwIfAborted()
        ready = true
        callerSignal?.removeEventListener('abort', onCallerAbort)
        return { agent, dispose }
      })
    } catch (error: unknown) {
      await dispose().catch(() => {})
      throw error
    }
  }
}

export default AgyAcpAgentFactory
