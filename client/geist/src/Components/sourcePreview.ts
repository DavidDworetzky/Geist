import type { MessageMatch } from './ChatMessageSearch';

export interface SourcePreview extends MessageMatch {
  source_id: string;
  timestamp: string | null;
  turn_id: string | null;
}

export async function fetchSourcePreview(
  path: '/agent/chat_sessions/citations/resolve' | '/api/v1/memory/source',
  body: object,
  signal: AbortSignal,
): Promise<SourcePreview> {
  const response = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    cache: 'no-store',
    signal,
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error('Source unavailable');
  const match: SourcePreview = await response.json();
  if (!Number.isSafeInteger(match?.chat_id) || match.chat_id < 1
    || typeof match.source_id !== 'string' || !/^[a-f0-9]{64}$/.test(match.source_id)
    || !Number.isSafeInteger(match.turn_index) || match.turn_index < 0
    || !['user', 'ai'].includes(match.role) || typeof match.title !== 'string'
    || typeof match.snippet !== 'string' || !match.snippet
    || (match.turn_id !== null && typeof match.turn_id !== 'string')
    || (match.timestamp !== null && (typeof match.timestamp !== 'string' || !Number.isFinite(Date.parse(match.timestamp))))) {
    throw new Error('Invalid source');
  }
  return match;
}
