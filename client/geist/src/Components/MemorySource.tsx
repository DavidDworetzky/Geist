import { useEffect, useRef, useState } from 'react';
import type { MessageMatch } from './ChatMessageSearch';
import { fetchSourcePreview, SourcePreview } from './sourcePreview';

export interface MemoryItem {
  memory_id: number;
  content: string;
  origin?: 'extracted' | 'edited' | 'summary' | 'unknown';
}

interface Props {
  item: MemoryItem;
  folderId: number | null;
  onOpen?: (target: MessageMatch) => void;
}

function explanation(origin: MemoryItem['origin']) {
  switch (origin) {
    case 'edited': return 'You edited this memory. The current wording is yours.';
    case 'summary': return 'Geist generated this summary from saved context. It may combine several messages.';
    default: return 'No verified source was saved for this memory.';
  }
}

export default function MemorySource({ item, folderId, onOpen }: Props) {
  const [expanded, setExpanded] = useState(false);
  const [preview, setPreview] = useState<SourcePreview>();
  const [failed, setFailed] = useState(false);
  const request = useRef<AbortController>();
  useEffect(() => () => request.current?.abort(), []);

  const resolve = async (previous?: SourcePreview) => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setPreview(undefined);
    setFailed(false);
    try {
      const match = await fetchSourcePreview('/api/v1/memory/source', {
        memory_id: item.memory_id, folder_id: folderId,
      }, controller.signal);
      if (controller.signal.aborted) return;
      if (match.role !== 'user' || (previous && (
        previous.source_id !== match.source_id || previous.chat_id !== match.chat_id
      ))) throw new Error('Source changed');
      if (previous) {
        setExpanded(false);
        onOpen?.(match);
      } else {
        setPreview(match);
      }
    } catch {
      if (!controller.signal.aborted) setFailed(true);
    }
  };

  return <div className="memory-source">
    <button type="button" aria-expanded={expanded} onClick={() => {
      request.current?.abort();
      setPreview(undefined);
      setExpanded(!expanded);
      if (!expanded && item.origin === 'extracted') void resolve();
    }}>Why this memory?</button>
    {expanded && <div className="memory-source-details" aria-live="polite">
      {item.origin !== 'extracted' ? <p>{explanation(item.origin)}</p>
        : failed ? <p role="status">The original message is unavailable.</p>
        : !preview ? <p role="status">Checking source…</p>
        : <>
          <strong>Extracted from your message</strong>
          <p>{preview.title || 'Untitled conversation'}
            {preview.timestamp && <time dateTime={preview.timestamp}>
              {' · '}{new Date(preview.timestamp).toLocaleDateString()}
            </time>}
          </p>
          <blockquote>{preview.snippet}</blockquote>
          {onOpen && <button type="button" onClick={() => void resolve(preview)}>
            Open original message
          </button>}
        </>}
    </div>}
  </div>;
}
