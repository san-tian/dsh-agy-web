/**
 * Durable sidecar store mapping DeepSeek Harness SessionIds to Antigravity
 * (`agy acp`) session IDs without introducing non-core event types into DSH's
 * JSONL session logs.
 */

import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { homedir } from 'node:os'

export interface SessionBinding {
  readonly agySessionId: string
  readonly cwd: string
  readonly updatedAt: number
  /** Wall-clock ms when history-sync last fetched updates from `agy`, used to avoid 1s timestamp truncation races. */
  readonly syncedAt?: number
  /** Snapshot of `<agySessionId>.db` (+ `-wal`) mtime/size on disk at last sync, used to detect external writes reliably despite `agy acp`'s in-memory summary cache. */
  readonly diskSig?: string
  /** Last synced upstream title from `agy`, used to detect renames without new messages. */
  readonly title?: string
  /** First human user/message id recorded in this DSH session, used for O(1) fork parent resolution. */
  readonly firstUserMsgId?: string
}

export class SessionBindingStore {
  private readonly filePath: string
  private readonly entries = new Map<string, SessionBinding>()

  constructor(filePath?: string) {
    const dshHome = process.env.DSH_HOME ?? join(homedir(), '.dsh-agy-web')
    this.filePath = filePath ?? join(dshHome, 'agy-acp-bindings.json')
    this.load()
  }

  get(dshSessionId: string): SessionBinding | undefined {
    return this.entries.get(dshSessionId)
  }

  findByAgySessionId(agySessionId: string): string | undefined {
    for (const [dshSessionId, binding] of this.entries.entries()) {
      if (binding.agySessionId === agySessionId) return dshSessionId
    }
    return undefined
  }

  findAllByFirstUserMsgId(firstUserMsgId: string): { readonly dshSessionId: string; readonly binding: SessionBinding }[] {
    const matches: { readonly dshSessionId: string; readonly binding: SessionBinding }[] = []
    for (const [dshSessionId, binding] of this.entries.entries()) {
      if (binding.firstUserMsgId === firstUserMsgId) {
        matches.push({ dshSessionId, binding })
      }
    }
    return matches
  }

  listAll(): { readonly dshSessionId: string; readonly binding: SessionBinding }[] {
    return [...this.entries.entries()].map(([dshSessionId, binding]) => ({ dshSessionId, binding }))
  }

  set(dshSessionId: string, binding: SessionBinding): void {
    this.entries.set(dshSessionId, binding)
    this.save()
  }

  delete(dshSessionId: string): void {
    if (!this.entries.delete(dshSessionId)) return
    this.save()
  }

  private load(): void {
    try {
      const raw = readFileSync(this.filePath, 'utf8')
      const parsed = JSON.parse(raw) as Record<string, unknown>
      if (typeof parsed !== 'object' || parsed === null) return
      for (const [key, value] of Object.entries(parsed)) {
        if (typeof value !== 'object' || value === null) continue
        const candidate = value as Partial<SessionBinding>
        if (typeof candidate.agySessionId === 'string' && typeof candidate.cwd === 'string') {
          this.entries.set(key, {
            agySessionId: candidate.agySessionId,
            cwd: candidate.cwd,
            updatedAt: typeof candidate.updatedAt === 'number' ? candidate.updatedAt : Date.now(),
            ...(typeof candidate.syncedAt === 'number' ? { syncedAt: candidate.syncedAt } : {}),
            ...(typeof candidate.diskSig === 'string' ? { diskSig: candidate.diskSig } : {}),
            ...(typeof candidate.title === 'string' ? { title: candidate.title } : {}),
            ...(typeof candidate.firstUserMsgId === 'string' ? { firstUserMsgId: candidate.firstUserMsgId } : {}),
          })
        }
      }
    } catch {
      // Fresh store or unreadable file: start empty.
    }
  }

  private save(): void {
    try {
      mkdirSync(dirname(this.filePath), { recursive: true })
      const obj = Object.fromEntries(this.entries.entries())
      const tmpPath = `${this.filePath}.${process.pid}.tmp`
      writeFileSync(tmpPath, JSON.stringify(obj, null, 2), 'utf8')
      renameSync(tmpPath, this.filePath)
    } catch {
      // Best-effort persistence: never crash an active turn over sidecar IO.
    }
  }
}
