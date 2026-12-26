import type { ChatPair } from '../chatTypes';

export interface QueuedTurn {
  id: string;
  prompt: string;
  status: 'queued' | 'running' | 'waiting' | 'review' | 'completed' | 'failed' | 'cancelled' | 'expired';
  reason: 'partial' | 'interrupted' | 'action' | 'changed' | null;
  completed: number;
  retries: number;
  run_id: string | null;
  interval_seconds: number | null;
  expires_at: string;
  updated_at: string;
  due_at: string;
}

export interface ContextPolicy {
  budget: number | null;
  keep_recent: number | null;
  excluded: number[];
}

export interface SessionState {
  items: QueuedTurn[];
  branch: { parent_id: number | null; turn: number; mode: 'fork' | 'edit' } | null;
  interrupted: { run_id: string; kind: 'action' | 'partial' } | null;
  context: ContextPolicy;
}

export interface HistorySelection {
  turns: ChatPair[];
  first: number;
  onEarlier?: () => void;
  loadingEarlier: boolean;
}

export function promptOnly(text: string) {
  // Enhanced prompts may contain attached file excerpts before the actual question.
  if (!text?.trimStart().startsWith('--- File: ')) return text || '';
  const marker = '\n\nUser Query: ';
  const index = text.lastIndexOf(marker);
  return index < 0 ? '' : text.slice(index + marker.length);
}

export async function sessionRequest<T>(
  chatId: number,
  path = '',
  method: 'GET' | 'POST' | 'PUT' | 'DELETE' = 'GET',
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch('/api/v1/sessions/' + chatId + path, {
    method, signal, cache: 'no-store',
    ...(body === undefined ? {} : {
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === 'string'
      ? error.detail : 'Could not update this conversation. Check the settings and try again.');
  }
  return response.status === 204 ? undefined as T : response.json();
}
