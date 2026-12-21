import React, { useCallback, useLayoutEffect, useRef, useState } from 'react';
import useCompleteText from '../Hooks/useCompleteText';
import type { UserSettings } from '../Hooks/useUserSettings';
import type { ChatPair } from '../chatTypes';

type Pair = Pick<ChatPair, 'user' | 'ai'>;

export function sideCommand(value: string) {
  const match = /^\s*\/(?:btw|side)(?:\s+|$)/i.exec(value);
  return match ? { question: value.slice(match[0].length).trim() } : null;
}

function recentText(turns: Pair[]): Pair[] {
  // Match SideConversationParams. Never forward tool calls, files or run metadata.
  const tail = (text: string) => (text || '').slice(-2048).replace(/^[\uDC00-\uDFFF]/, '');
  const pairs: Pair[] = [];
  const marker = '\n\nUser Query: ';
  for (let index = turns.length - 1; index >= 0 && pairs.length < 8; index--) {
    const { user, ai } = turns[index];
    let query = user;
    if (user?.trimStart().startsWith('--- File: ')) {
      // An excerpt can itself contain a query marker. Keep only the final query.
      const boundary = user.lastIndexOf(marker);
      if (boundary < 0) continue;
      query = user.slice(boundary + marker.length);
    }
    const prompt = tail(query);
    if (prompt.trim()) pairs.push({ user: prompt, ai: tail(ai) });
  }
  return pairs.reverse();
}

interface SideOptions {
  chatId?: string;
  assignedId: number | null;
  disabled: boolean;
  userSettings: UserSettings | null;
  localOnly: boolean;
}

interface Snapshot {
  history: Pair[];
  localOnly: boolean;
}

export function useSideConversation({ chatId, assignedId, disabled, localOnly, userSettings }: SideOptions) {
  const { completeText, activeTurn, loading, error, cancelGeneration, resetChatSession } = useCompleteText(userSettings);
  const [context, setContext] = useState<Snapshot | null>(null);
  const [turns, setTurns] = useState<Pair[]>([]);
  const [draft, setDraft] = useState('');
  const input = useRef<HTMLTextAreaElement>(null);
  const log = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const previousChat = useRef(chatId);

  const close = useCallback(() => {
    if (!context) return;
    resetChatSession();
    setContext(null);
    setTurns([]);
    setDraft('');
  }, [context, resetChatSession]);

  useLayoutEffect(() => {
    const previous = previousChat.current;
    previousChat.current = chatId;
    // A new main chat receives its permanent URL when the first answer arrives.
    if (previous === chatId || (!previous && chatId === String(assignedId))) return;
    close();
  }, [chatId, assignedId, close]);

  useLayoutEffect(() => {
    if (localOnly) setContext(current => current && !current.localOnly
      ? { ...current, localOnly: true } : current);
  }, [localOnly]);

  useLayoutEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [activeTurn, turns, error]);

  const send = (question: string, snapshot: Snapshot) => {
    const prompt = question.trim();
    if (disabled || loading || !prompt) return;
    void completeText(prompt, null, undefined, {
      sideContext: {
        context: recentText([...snapshot.history, ...turns]),
        local_only: snapshot.localOnly || localOnly,
        source_chat_id: chatId ? Number(chatId) : assignedId ?? undefined,
      },
      onFinal: response => {
        const answer = Array.isArray(response.message) ? response.message[0] : response.message;
        setTurns(previous => [...previous, { user: prompt, ai: answer }]);
      },
    });
  };

  const open = (history: ChatPair[], question = '') => {
    if (disabled) return;
    const snapshot = context ?? { history: recentText(history), localOnly };
    setContext(snapshot);
    input.current?.focus();
    if (question) send(question, snapshot);
  };

  const dismiss = () => {
    close();
    trigger.current?.focus();
  };

  const submit = () => {
    if (!context || disabled || loading || !draft.trim()) return;
    send(draft, context);
    setDraft('');
    input.current?.focus();
  };

  const panel = context && (
    <section className="side-chat" aria-label="Side conversation" onKeyDown={event => {
      if (event.key === 'Escape' && !event.nativeEvent.isComposing) {
        event.preventDefault();
        dismiss();
      }
    }}>
      <header>
        <strong>Side chat</strong>
        <button type="button" className="button button-small button-secondary" onClick={dismiss}>
          Close and discard
        </button>
      </header>
      <p>Uses recent chat text. Geist won’t save these messages or run tools.</p>
      <div className="side-chat-log" ref={log} role="log" aria-label="Side messages" aria-busy={loading}>
        {turns.map((turn, index) => (
          <React.Fragment key={index}>
            <div className="side-question">{turn.user}</div>
            <div>{turn.ai}</div>
          </React.Fragment>
        ))}
        {activeTurn && <>
          <div className="side-question">{activeTurn.prompt}</div>
          {activeTurn.message && <div>{activeTurn.message}</div>}
          {loading && !activeTurn.message && (
            <p role="status">{activeTurn.model_load?.state === 'loading' ? activeTurn.model_load.detail : 'Thinking…'}</p>
          )}
          {activeTurn.status === 'failed' && activeTurn.model_load?.error_code && (
            <div role="alert">{activeTurn.model_load.detail}</div>
          )}
          {activeTurn.status === 'cancelled' && <p role="status">Stopped</p>}
        </>}
        {error && <div role="alert">{error}</div>}
      </div>
      <form onSubmit={event => { event.preventDefault(); submit(); }}>
        <textarea
          ref={input}
          autoFocus
          className="form-control"
          aria-label="Side question"
          placeholder={turns.length ? 'Ask a follow-up…' : 'Ask a side question…'}
          rows={2}
          maxLength={20000}
          value={draft}
          onChange={event => setDraft(event.target.value)}
          onKeyDown={event => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing
              && event.nativeEvent.keyCode !== 229) {
              event.preventDefault();
              submit();
            }
          }}
        />
        {loading ? (
          <button type="button" className="button button-secondary" onClick={() => void cancelGeneration()}
            disabled={activeTurn?.status === 'cancelling'}>Stop side reply</button>
        ) : (
          <button type="submit" className="button" disabled={disabled || !draft.trim()}>Ask</button>
        )}
      </form>
    </section>
  );

  return { open, close, trigger, panel, isOpen: context !== null, busy: loading };
}
