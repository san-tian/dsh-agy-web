/**
 * Model-catalog adapter exposing Antigravity's live `agy acp` model roster
 * to DeepSeek Harness's Web UI model selector.
 *
 * Execution itself never runs through DSH's LLM pipeline — every turn is
 * driven natively inside `agy acp`.
 */

import {
  LlmAdapter,
  LlmError,
  type GenerateOptions,
  type LlmModelInfo,
  type LlmProviderInfo,
  type LlmResolvedModelInfo,
  type StreamChunk,
} from '@deepseek-ai/dsh-llm'
import type { AcpModelInfo } from './acp-client.js'

export const AGY_PROVIDER_ID = 'antigravity'

const FALLBACK_MODELS: readonly AcpModelInfo[] = [
  { modelId: 'gemini-4-neon-high', name: 'Gemini 4 Neon (High)' },
  { modelId: 'gemini-4-carbon-high', name: 'Gemini 4 Carbon (High)' },
  { modelId: 'claude-sonnet-5-5-high', name: 'Claude Sonnet 5.5 (High)' },
]

export class AgyLlmAdapter extends LlmAdapter {
  private models: AcpModelInfo[] = [...FALLBACK_MODELS]
  private defaultModelId: string = FALLBACK_MODELS[0].modelId
  private contextWindow = 1_048_576

  override providerInfo(provider: string): LlmProviderInfo {
    return {
      id: provider,
      name: 'Antigravity (agy)',
    }
  }

  /** Replace the advertised model roster with the live models returned by `agy acp`. */
  updateModels(available: readonly AcpModelInfo[], currentModelId?: string): boolean {
    if (available.length === 0) return false
    const previousKey = this.models.map(m => `${m.modelId}:${m.name}`).join('|')
    const nextKey = available.map(m => `${m.modelId}:${m.name}`).join('|')
    this.models = [...available]
    if (currentModelId !== undefined && currentModelId.length > 0) {
      this.defaultModelId = currentModelId
    } else if (this.models.length > 0) {
      this.defaultModelId = this.models[0].modelId
    }
    return previousKey !== nextKey
  }

  updateContextWindow(tokens: number): void {
    if (Number.isSafeInteger(tokens) && tokens > 0) {
      this.contextWindow = tokens
    }
  }

  getDefaultModelId(): string {
    return this.defaultModelId
  }

  override async listModels(provider: string): Promise<readonly LlmModelInfo[]> {
    return this.models.map(model => ({
      id: model.modelId,
      provider,
      name: model.name,
      ...(model.description === undefined ? {} : { description: model.description }),
    }))
  }

  override async resolveModel(provider: string, model: string): Promise<LlmResolvedModelInfo> {
    const found = this.models.find(entry => entry.modelId === model)
    return {
      id: model,
      provider,
      name: found?.name ?? model,
      ...(found?.description === undefined ? {} : { description: found.description }),
      context: { contextWindow: this.contextWindow },
      inputModalities: ['text', 'image'],
    }
  }

  override async *stream(_options: GenerateOptions): AsyncIterable<StreamChunk> {
    throw new LlmError(
      'Direct DSH LLM calls are disabled when using dsh-agent-agy-acp; turns execute natively via agy acp.',
      'INVALID_REQUEST',
    )
  }
}
