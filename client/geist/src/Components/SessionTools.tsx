import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { HistorySelection, promptOnly, QueuedTurn, sessionRequest, SessionState } from './sessionApi';
import { sideCommand } from './SideConversation';
import TurnDialog from './TurnDialog';
import SessionContext from './SessionContext';
import './SessionTools.css';

interface Props extends HistorySelection {
  chatId: number;
  running: boolean;
  model: string;
  composerText?: string;
  unsent: boolean;
  onBranch: (id: number, draft: string) => void;
  onHistoryChange: () => void;
  onBlock?: (reason: 'running' | 'review' | null) => void;
}

const active = (item: QueuedTurn) => ['running', 'review', 'queued', 'waiting'].includes(item.status);
const time = (date: string) => new Date(date).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
const actionReview = 'An action may already have happened. Verify the result before starting new work.';
const partialReview = 'A reply was interrupted after output began. Check the saved text before continuing.';

function explanation(item: QueuedTurn) {
  switch (item.reason) {
    case 'changed': return 'The destination or access changed. Check the selected model and privacy settings.';
    case 'action': return actionReview;
    case 'partial': return partialReview;
    case 'interrupted': return 'The app stopped during this turn. Check the conversation for a saved reply.';
    default: return 'Check the outcome before continuing.';
  }
}

function QueueItem({ item, index, count, onMove, onStop }: {
  item: QueuedTurn;
  index: number;
  count: number;
  onMove: (direction: 'up' | 'down') => void;
  onStop: () => void;
}) {
  return <li className="session-card">
    <div className="turn-actions">
      <strong>{item.status === 'waiting' ? 'Waiting for connection' : item.status === 'review'
        ? 'Needs review' : item.status === 'running' ? 'Running' : 'Queued'}</strong>
      {item.interval_seconds && <small>Every {item.interval_seconds / 60} min · {item.completed} of 24 runs</small>}
      {item.status !== 'review' && <small>Expires {time(item.expires_at)}</small>}
    </div>
    <div className="session-prompt">{item.prompt}</div>
    {item.status === 'waiting' && <p>Retry {item.retries} at {time(item.due_at)}.
      No response started. Only this prompt will retry.</p>}
    {item.status === 'review' && <p role="alert">{explanation(item)} Geist will not replay this turn.</p>}
    {item.status === 'queued' && item.completed > 0 && <p>Next run at {time(item.due_at)}</p>}
    <div className="turn-actions">
      {item.status === 'queued' && <>
        <button type="button" disabled={index === 0} onClick={() => onMove('up')}>Move up</button>
        <button type="button" disabled={index + 1 === count} onClick={() => onMove('down')}>Move down</button>
      </>}
      <button type="button" className={item.status === 'review' ? '' : 'turn-danger'} onClick={onStop}>
        {item.status === 'review' ? 'Reviewed · discard task' : item.interval_seconds
          ? 'Stop repeat' : item.status === 'waiting' ? 'Cancel wait' : 'Stop task'}
      </button>
    </div>
  </li>;
}

type Section = 'Queue' | 'Branch' | 'Context';

export default function SessionTools({
  chatId, running, model, composerText, unsent, onHistoryChange, onBranch, onBlock, ...history
}: Props) {
  const [open, setOpen] = useState(false);
  const [section, setSection] = useState<Section>('Queue');
  const [state, setState] = useState<SessionState>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [loadError, setLoadError] = useState('');
  const [note, setNote] = useState('');
  const [refresh, setRefresh] = useState(0);
  const [prompt, setPrompt] = useState('');
  const [interval, setIntervalSeconds] = useState(0);
  const [expiry, setExpiry] = useState(1800);
  const [position, setPosition] = useState<number>();
  const changed = useRef(onHistoryChange);
  const receipt = useRef<string>();
  const mounted = useRef(true);

  useLayoutEffect(() => { changed.current = onHistoryChange; }, [onHistoryChange]);
  useLayoutEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    if (busy) return;
    const controller = new AbortController();
    let timeout: number;
    const poll = async () => {
      let again = open;
      try {
        const next = await sessionRequest<SessionState>(chatId, '', 'GET', undefined, controller.signal);
        if (controller.signal.aborted || !Array.isArray(next?.items)) return;
        setLoadError('');
        setState(next);
        again ||= next.items.some(i => active(i) && i.status !== 'review');
        const stamp = next.items.filter(i => i.completed || i.reason === 'partial')
          .map(i => i.id + '-' + i.completed + '-' + i.reason).sort().join('/');
        if (!running || receipt.current === undefined) {
          if (receipt.current !== undefined && stamp && stamp !== receipt.current) changed.current();
          receipt.current = stamp;
        }
      } catch {
        if (controller.signal.aborted) return;
        setLoadError('Could not read session status. Check your connection and retry.');
        again = true;
      }
      if (again && !controller.signal.aborted) timeout = window.setTimeout(poll, 2500);
    };
    // Hydrate saved work after the transcript. Opening the panel always refreshes immediately.
    timeout = window.setTimeout(poll, open ? 0 : 400);
    return () => { controller.abort(); window.clearTimeout(timeout); };
  }, [chatId, open, busy, running, refresh]);

  const act = async (path: string, method: 'POST' | 'DELETE' | 'PUT', data?: unknown, message = '') => {
    setBusy(true);
    setNote('');
    setError('');
    try {
      const result = await sessionRequest<{ chat_id: number; draft: string | null }>(chatId, path, method, data);
      if (!mounted.current) return;
      if (path === '/branch') {
        onBranch(result.chat_id, result.draft || '');
        return;
      }
      if (path === '/queue') setPrompt('');
      setNote(message);
      setRefresh(revision => revision + 1);
    } catch (failure) {
      if (mounted.current) setError(failure instanceof Error ? failure.message : 'Could not update this conversation.');
    } finally {
      if (mounted.current) setBusy(false);
    }
  };

  const outstanding = state?.items.filter(active) ?? [];
  const queued = outstanding.filter(i => i.status === 'queued');
  const finished = state?.items.filter(i => !active(i)) ?? [];
  const review = !!state?.interrupted || outstanding.some(i => i.status === 'review');
  const waiting = outstanding.find(i => i.status === 'waiting');
  const working = outstanding.some(i => i.status === 'running');
  const choice = position ?? (history.first + history.turns.length);
  const selected = history.turns[choice - history.first - 1];

  useLayoutEffect(() => {
    onBlock?.(review ? 'review' : working ? 'running' : null);
    return () => onBlock?.(null);
  }, [onBlock, review, working]);

  const branch = (mode: 'fork' | 'edit') => {
    if (!selected || running) return;
    if (unsent && !window.confirm('Open a separate branch and discard the unsent message and attachments?')) return;
    void act('/branch', 'POST', {
      position: choice, mode, turn_id: selected.turn_id, run_id: selected.run_id,
    });
  };

  return <>
    <button type="button" aria-haspopup="dialog" aria-expanded={open}
      title="Queue background prompts, branch this chat or inspect context"
      onClick={() => { setOpen(true); setError(''); setNote(''); if (review) setSection('Queue'); }}>
      Session{review ? ' · Review' : waiting ? ' · Waiting' : working ? ' · Running'
        : outstanding.length ? ' · ' + outstanding.length : ''}
    </button>
    {open && <TurnDialog wide title="Session tools" busy={busy} onClose={() => setOpen(false)}>
      <div className="turn-actions session-nav">
        {(['Queue', 'Branch', 'Context'] as const).map(tab => <button key={tab} type="button"
          disabled={busy} aria-pressed={tab === section}
          onClick={() => { setSection(tab); setNote(''); setError(''); }}>{tab}</button>)}
      </div>
      {loadError && <p role="alert">{loadError} <button type="button"
        onClick={() => setRefresh(n => n + 1)}>Retry status</button></p>}
      {error && <p role="alert">{error}</p>}
      {note && <p role="status">{note}</p>}
      {!state && !loadError && <p role="status">Loading this conversation…</p>}
      {state && <fieldset className="turn-fields" disabled={busy || !!loadError}>
        {section === 'Queue' && <>
          {state.interrupted && <section className="session-card">
            <h3>Review interrupted work</h3>
            <p role="alert">{state.interrupted.kind === 'action' ? actionReview : partialReview}</p>
            <p>Reviewing ends the interrupted goal without repeating its actions.</p>
            <div><button type="button" onClick={() => void act('/review', 'POST',
              { run_id: state.interrupted?.run_id }, 'Review recorded. The interrupted turn was not replayed.')}>
              I checked the outcome
            </button></div>
          </section>}
          {outstanding.length > 0 && <ol className="session-items" aria-label="Outstanding work">
            {outstanding.map(item => <QueueItem key={item.id} item={item} index={queued.indexOf(item)}
              count={queued.length}
              onMove={direction => void act('/queue/' + item.id + '/move', 'POST', { direction })}
              onStop={() => void act('/queue/' + item.id, 'DELETE')} />)}
          </ol>}
          <h3>Run in the background</h3>
          <p>After the current turn, Geist sends the prompt and chat history to {model}.
            Each turn uses text only, with tools, attachments, skills and memory lookup off.
            Keep the app running. Use the main composer to steer the current turn immediately.</p>
          <label>Background prompt
            <textarea rows={3} value={prompt} maxLength={20000} onChange={e => setPrompt(e.target.value)} />
          </label>
          {composerText?.trim() && !sideCommand(composerText) && <div>
            <button type="button" onClick={() => setPrompt(composerText)}>Copy composer text</button>
          </div>}
          <div className="session-grid">
            <label>Repeat
              <select value={interval} onChange={e => setIntervalSeconds(Number(e.target.value))}>
                <option value={0}>Run once</option>
                {[1, 5, 15, 60].map(n => <option key={n} value={n * 60}>Every {n} min</option>)}
              </select>
            </label>
            <label>Expire after
              <select value={expiry} onChange={e => setExpiry(Number(e.target.value))}>
                {[5, 15, 30, 60, 180, 360].map(n => <option key={n} value={n * 60}>{n} min</option>)}
              </select>
            </label>
          </div>
          <small>Geist retries a lost connection until expiry only when no response has started.
            {interval > 0 && ' Repeats stop at expiry or 24 runs, whichever comes first.'}</small>
          {interval >= expiry && <p role="alert">Choose an expiry later than the repeat interval.</p>}
          {sideCommand(prompt) && <p role="alert">Use Side chat to keep a question temporary.</p>}
          <div>
            <button type="button" className="button"
              disabled={!!review || !prompt.trim() || !!sideCommand(prompt) || prompt.length > 20000 || interval >= expiry}
              onClick={() => void act('/queue', 'POST', {
                prompt, expires_in: expiry, interval_seconds: interval || null,
              }, 'Prompt queued.')}>{interval ? 'Start repeating prompt' : 'Queue prompt'}</button>
          </div>
          {!!finished.length && <details>
            <summary>Recent background activity</summary>
            {finished.slice().reverse().map(item => <p key={item.id}>
              {time(item.updated_at)} · {item.status} · {item.completed} completed
            </p>)}
          </details>}
        </>}
        {section === 'Branch' && <>
          <h3>Continue in a separate chat</h3>
          {state.branch && <p>Branched {state.branch.mode === 'edit' ? 'before' : 'after'} turn {state.branch.turn}
            {state.branch.parent_id ? ' of chat ' + state.branch.parent_id : ' · source chat deleted'}</p>}
          <p>Copy visible messages and privacy settings. Screenshots, tool actions, approvals,
            queued prompts and goal state stay in the original chat.</p>
          {history.onEarlier && <div><button type="button" disabled={history.loadingEarlier}
            onClick={history.onEarlier}>Load earlier turns</button></div>}
          {history.turns.length ? <>
            <label>Branch point
              <select value={choice} onChange={e => setPosition(Number(e.target.value))}>
                {history.turns.map((turn, index) => {
                  const number = history.first + index + 1;
                  return <option value={number} key={number}>{number}. {promptOnly(turn.user).slice(0, 120)}</option>;
                })}
              </select>
            </label>
            {selected && <div className="skill-instructions">{promptOnly(selected.user)}</div>}
            <div className="turn-actions">
              <button type="button" className="button" disabled={running || !selected}
                onClick={() => branch('fork')}>Fork after this turn</button>
              <button type="button" disabled={running || !selected}
                onClick={() => branch('edit')}>Edit prompt in new branch</button>
            </div>
            <small>Editing copies earlier turns and puts this question in the composer for your review.</small>
          </> : <p>Save a message to create a branch.</p>}
        </>}
        {section === 'Context' && <SessionContext key={JSON.stringify(state.context)}
          {...history} chatId={chatId} policy={state.context} running={running || working}
          composerLength={Array.from(composerText || '').length}
          onSave={body => void act('/context', body ? 'PUT' : 'DELETE', body ?? undefined,
            body ? 'History budget applied.' : 'Standard history restored.')} />}
      </fieldset>}
    </TurnDialog>}
  </>;
}
