import React, { useEffect, useRef, useState } from 'react';
import type { ChatPair, HistoryReference } from '../chatTypes';
import type { MessageMatch } from './ChatMessageSearch';

interface Props {
  turn: ChatPair;
  chatId?: number | null;
  onOpen?: (target: MessageMatch) => void;
}

interface Preview extends MessageMatch {
  source_id: string;
  timestamp: string | null;
  turn_id: string | null;
}

function savedSources(turn: ChatPair): HistoryReference[] {
  if (!turn.run_id || (turn.status && turn.status !== 'completed')) return [];
  const calls = turn.tool_calls?.filter(call => call.name === 'history.search');
  if (calls?.length !== 1 || calls[0].status !== 'succeeded') return [];
  const refs = calls[0].preview?.sources;
  if (!Array.isArray(refs) || refs.length > 10 || !refs.every((ref, index) =>
    ref?.number === index + 1 && Number.isSafeInteger(ref.chat_id) && ref.chat_id > 0
    && typeof ref.source_id === 'string' && /^[a-f0-9]{64}$/.test(ref.source_id)
  )) return [];
  return refs;
}

export default function CitedAnswer({ turn, chatId, onOpen }: Props) {
  const sources = savedSources(turn);
  if (!chatId || !turn.run_id || !onOpen || !sources.length || typeof turn.ai !== 'string') {
    return <>{turn.ai}</>;
  }
  return <AnswerSources key={`${chatId}-${turn.run_id}`} answer={turn.ai}
    chatId={chatId} runId={turn.run_id} sources={sources} onOpen={onOpen} />;
}

function AnswerSources({ answer, chatId, runId, sources, onOpen }: {
  answer: string;
  chatId: number;
  runId: string;
  sources: HistoryReference[];
  onOpen: (target: MessageMatch) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const [selected, setSelected] = useState<number>();
  const [preview, setPreview] = useState<Preview>();
  const [failed, setFailed] = useState(false);
  const request = useRef<AbortController>();
  useEffect(() => () => request.current?.abort(), []);

  const resolve = async (ref: HistoryReference, open = false) => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setExpanded(true);
    setSelected(ref.number);
    setPreview(undefined);
    setFailed(false);
    try {
      const response = await fetch('/agent/chat_sessions/citations/resolve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        cache: 'no-store',
        signal: controller.signal,
        body: JSON.stringify({ destination_chat_id: chatId, run_id: runId, number: ref.number }),
      });
      if (!response.ok) throw new Error();
      const match: Preview = await response.json();
      if (controller.signal.aborted) return;
      if (match?.source_id !== ref.source_id || match.chat_id !== ref.chat_id
        || !Number.isSafeInteger(match.turn_index) || match.turn_index < 0
        || !['user', 'ai'].includes(match.role) || typeof match.title !== 'string'
        || typeof match.snippet !== 'string'
        || (match.turn_id !== null && typeof match.turn_id !== 'string')
        || (match.timestamp !== null && (typeof match.timestamp !== 'string' || !Number.isFinite(Date.parse(match.timestamp))))) {
        throw new Error();
      }
      if (open) {
        setExpanded(false);
        setSelected(undefined);
        onOpen(match);
      } else {
        setPreview(match);
      }
    } catch {
      if (!controller.signal.aborted) setFailed(true);
    }
  };

  // Leave code examples and Markdown links alone. Only bind numbers issued by the tool.
  const parts = answer.split(/(```[\s\S]*?```|`[^`\n]*`|\[(?:[1-9]|10)\](?!\())/g);
  return <>
    {parts.map((part, index) => {
      if (index % 2 === 0 || !part.startsWith('[')) return part;
      const source = sources[Number(part.slice(1, -1)) - 1];
      return source ? <button type="button" className="citation-marker" key={index}
        aria-label={`Preview source ${source.number}`} aria-expanded={expanded && selected === source.number}
        onClick={() => void resolve(source)}>{part}</button> : part;
    })}
    <section className="citation-sources" aria-label="Conversation sources">
      <button className="citation-toggle" type="button" aria-expanded={expanded} onClick={() => {
        request.current?.abort();
        setSelected(undefined);
        setPreview(undefined);
        setExpanded(!expanded);
      }}>
        <span aria-hidden="true">{expanded ? '▾' : '▸'}</span>
        {sources.length} {sources.length === 1 ? 'source' : 'sources'}
      </button>
      {expanded && <>
        <div className="citation-options">
          {sources.map(source => <button type="button" key={source.number}
            aria-pressed={selected === source.number} onClick={() => void resolve(source)}>
            Source {source.number}{source.version === 'semantic-v1' && ' (semantic)'}
          </button>)}
        </div>
        {selected && <div className="citation-preview" aria-live="polite">
          {failed ? <span role="status">This source is no longer available.</span>
            : !preview ? <span role="status">Checking source…</span>
            : <>
              <strong>{preview.title || 'Untitled conversation'}</strong>
              <div className="citation-meta">
                {preview.role === 'user' ? 'User' : 'Geist'}
                {preview.timestamp && <time dateTime={preview.timestamp}>
                  {' · '}{new Date(preview.timestamp).toLocaleString()}
                </time>}
              </div>
              {sources[selected - 1]?.version === 'semantic-v1' && (
                <p className="citation-meta">Semantic match. Check the original wording and details.</p>
              )}
              <blockquote>{preview.snippet}</blockquote>
              <button type="button" className="button"
                onClick={() => void resolve(sources[selected - 1], true)}>
                Open original message
              </button>
            </>}
        </div>}
      </>}
    </section>
  </>;
}
