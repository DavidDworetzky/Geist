import React, { useEffect, useState } from 'react';

export interface MessageMatch {
  turn_id?: string | null;
  chat_id: number;
  turn_index: number;
  role: 'user' | 'ai';
  title: string;
  snippet: string;
}

type Cursor = Pick<MessageMatch, 'chat_id' | 'turn_index' | 'role'>;
interface PageRequest {
  before_chat_id: number | null;
  resume_at?: Cursor | null;
}

interface Props {
  query: string;
  folder: number | 'all';
  titles: Record<string, string>;
  onOpen: (match: MessageMatch) => void;
}

export default function ChatMessageSearch({ query, folder, titles, onOpen }: Props) {
  const [matches, setMatches] = useState<MessageMatch[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [request, setRequest] = useState<PageRequest>({ before_chat_id: null });
  const [next, setNext] = useState<PageRequest | null>(null);
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        let before = request.before_chat_id;
        let resume = request.resume_at;
        const matches: MessageMatch[] = [];
        do {
          const response = await fetch('/agent/chat_sessions/search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query, before_chat_id: before, resume_at: resume, page_size: 50 - matches.length, folder_id: folder === 'all' ? null : folder }),
            signal: controller.signal,
          });
          if (!response.ok) throw new Error('Search failed');
          const page: PageRequest & { matches: MessageMatch[] } = await response.json();
          if (controller.signal.aborted) return;
          const cursor = page.before_chat_id;
          const continuation = page.resume_at;
          if (continuation != null && (cursor !== null || !Number.isSafeInteger(continuation.chat_id)
            || continuation.chat_id < 1 || !Number.isSafeInteger(continuation.turn_index)
            || continuation.turn_index < 0 || !['user', 'ai'].includes(continuation.role))) {
            throw new Error('Invalid search continuation');
          }
          if (!Array.isArray(page.matches) || page.matches.length > 50 - matches.length || page.matches.some(match =>
            !match || !Number.isInteger(match.chat_id) || !Number.isInteger(match.turn_index)
            || !['user', 'ai'].includes(match.role) || typeof match.title !== 'string'
            || typeof match.snippet !== 'string'
          ) || (cursor !== null && (!Number.isSafeInteger(cursor) || cursor < 1 || (before !== null && cursor >= before)))) {
            throw new Error('Invalid search response');
          }
          matches.push(...page.matches);
          before = cursor;
          resume = continuation;
        } while (before !== null && matches.length < 50);
        setNext(before !== null || resume ? { before_chat_id: before, resume_at: resume } : null);
        setMatches(previous => [...(previous ?? []), ...matches]);
        setLoading(false);
      } catch {
        if (!controller.signal.aborted) {
          setFailed(true);
          setLoading(false);
        }
      }
    }, request.resume_at || request.before_chat_id ? 0 : 450);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [query, folder, request]);

  return <section aria-label="Matching messages">
    <div className="chat-drawer-section-title">Matching messages</div>
    {failed && <p role="alert">Could not search messages.</p>}
    {!matches ? !failed && <p role="status">Searching messages…</p>
      : matches.length === 0 ? <p>No matching messages</p>
      : <>
        {matches.map(match => <button type="button" className="list-link chat-session-link"
          key={`${match.chat_id}-${match.turn_index}-${match.role}`} onClick={() => onOpen(match)}>
          <span className="chat-history-item">{titles[match.chat_id] || match.title || 'New Chat'}</span>
          <span>{match.role === 'user' ? 'User' : 'Geist'} · {match.snippet}</span>
        </button>)}
        {next && <button type="button" className="button" disabled={loading} onClick={() => {
          setLoading(true);
          setFailed(false);
          setRequest({ ...next });
        }}>{loading ? 'Searching…' : 'Show more matches'}</button>}
      </>}
  </section>;
}
