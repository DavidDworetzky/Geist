import React, { useEffect, useState } from 'react';

export interface MessageMatch {
  turn_id?: string | null;
  chat_id: number;
  turn_index: number;
  role: 'user' | 'ai';
  title: string;
  snippet: string;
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
  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        let before: number | null = null;
        const matches: MessageMatch[] = [];
        do {
          const response = await fetch('/agent/chat_sessions/search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query, before_chat_id: before, folder_id: folder === 'all' ? null : folder }),
            signal: controller.signal,
          });
          if (!response.ok) throw new Error('Search failed');
          const page: { matches: MessageMatch[]; before_chat_id: number | null } = await response.json();
          if (controller.signal.aborted) return;
          const cursor = page.before_chat_id;
          if (!Array.isArray(page.matches) || page.matches.some(match =>
            !match || !Number.isInteger(match.chat_id) || !Number.isInteger(match.turn_index)
            || !['user', 'ai'].includes(match.role) || typeof match.title !== 'string'
            || typeof match.snippet !== 'string'
          ) || (cursor !== null && (!Number.isSafeInteger(cursor) || cursor < 1 || (before !== null && cursor >= before)))) {
            throw new Error('Invalid search response');
          }
          matches.push(...page.matches);
          before = page.before_chat_id;
        } while (before !== null && matches.length < 50);
        setMatches(matches.slice(0, 50));
      } catch {
        if (!controller.signal.aborted) setFailed(true);
      }
    }, 450);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [query, folder]);

  return <section aria-label="Matching messages">
    <div className="chat-drawer-section-title">Matching messages</div>
    {failed ? <p role="alert">Could not search messages.</p>
      : !matches ? <p role="status">Searching messages…</p>
      : matches.length === 0 ? <p>No matching messages</p>
      : <>
        {matches.length === 50 && <p>Showing the first 50 matches. Refine your search for more specific results.</p>}
        {matches.map(match => <button type="button" className="list-link chat-session-link"
          key={`${match.chat_id}-${match.turn_index}-${match.role}`} onClick={() => onOpen(match)}>
          <span className="chat-history-item">{titles[match.chat_id] || match.title || 'New Chat'}</span>
          <span>{match.role === 'user' ? 'User' : 'Geist'} · {match.snippet}</span>
        </button>)}
      </>}
  </section>;
}
