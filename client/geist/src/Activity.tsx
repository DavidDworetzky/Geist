import React, { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import UsageReport from './Components/UsageReport';
import './Activity.css';

type Delivery = {
  reference: string;
  name: string;
  status: string;
  page_status?: 'baseline' | 'unchanged' | 'refreshed' | null;
  kind: 'result' | 'failure';
  finished_at: string;
  trigger: string;
  read: boolean;
  chat_id: number | null;
  error?: string;
  output?: string;
  notification: 'off' | 'silent' | 'queued' | 'uncertain' | 'sent' | 'failed';
  attempt: number;
};

const inbox = '/api/v1/activity/inbox';
const when = (value: string) => new Date(value).toLocaleString();
const validRef = (value: string) => /^[0-9a-f]{32}$/.test(value);
function outcome(item: Delivery) {
  if (item.page_status === 'baseline') return 'Page baseline saved';
  if (item.page_status === 'unchanged') return 'No page changes';
  if (item.page_status === 'refreshed') return 'Page summary refreshed';
  return item.status.replace(/_/g, ' ');
}
const stateText = {
  off: 'Saved locally',
  silent: 'Recorded locally. No model or desktop notification was needed.',
  queued: 'Waiting for desktop notifications to be enabled and connected.',
  sent: 'Desktop notification sent',
  failed: 'Desktop notification failed. The result is saved.',
  uncertain: 'Delivery unconfirmed. Check your notifications before trying again.',
};

function Result({ reference }: { reference: string }) {
  const [entry, setEntry] = useState<Delivery>();
  const [error, setError] = useState('');
  const [sending, setSending] = useState(false);
  const [revision, setRevision] = useState(0);
  const [checking, setChecking] = useState(false);

  useEffect(() => {
    if (!validRef(reference)) {
      setError('Invalid result link.');
      return;
    }
    const controller = new AbortController();
    const signal = controller.signal;
    const load = async () => {
      setChecking(true);
      setError('');
      try {
        const response = await fetch(inbox + '/' + reference, { signal });
        if (!response.ok) throw new Error();
        const item: Delivery = await response.json();
        if (signal.aborted) return;
        if (item.reference !== reference) throw new Error();
        setEntry(item);
        if (!item.read) {
          const read = await fetch(inbox + '/' + reference + '/read', { method: 'POST', signal });
          if (!read.ok) throw new Error();
        }
      } catch {
        if (!signal.aborted) setError('Could not open or mark this result as read. Check that it still belongs to this workspace.');
      } finally {
        if (!signal.aborted) setChecking(false);
      }
    };
    void load();
    return () => controller.abort();
  }, [reference, revision]);

  async function retry(item: Delivery) {
    setSending(true);
    setError('');
    try {
      const response = await fetch(inbox + '/' + reference + '/retry', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ attempt: item.attempt }),
      });
      if (!response.ok) throw new Error();
      setEntry({ ...item, notification: 'queued' });
    } catch {
      setError('Could not queue this notification. Reopen the result to check its status.');
    } finally {
      setSending(false);
    }
  }

  return (
    <article className="activity-detail">
      <Link to="/activity">← All results</Link>
      {error && <p role="alert">{error}</p>}
      {!entry && !error && <p role="status">Opening result…</p>}
      {entry && <>
        <h2>{entry.name}</h2>
        <p>{entry.trigger === 'manual' ? 'Manual test' : 'Scheduled run'} · {when(entry.finished_at)}</p>
        <strong className={'activity-outcome ' + entry.kind}>{outcome(entry)}</strong>
        {entry.error && <p className="activity-message">{entry.error}</p>}
        {entry.output && <div className="activity-output">{entry.output}</div>}
        {entry.chat_id ? <Link className="button button-secondary" to={'/chat/' + entry.chat_id}>Open conversation</Link>
          : ['timed_out', 'cancelled'].includes(entry.status) ? <>
            <p>A partial conversation may still be saving.</p>
            <button className="button button-secondary" disabled={checking || sending} onClick={() => setRevision(n => n + 1)}>
              {checking ? 'Checking…' : 'Check for conversation'}
            </button>
          </>
          : <p>No conversation is available for this run.</p>}
        <div className="activity-receipt">
          <span role="status">{stateText[entry.notification]}</span>
          {['failed', 'uncertain'].includes(entry.notification) &&
            <button className="button button-secondary" disabled={sending || checking} onClick={() => void retry(entry)}>
              Retry notification only
            </button>}
        </div>
      </>}
    </article>
  );
}

function Inbox() {
  const [filter, setFilter] = useState('');
  const [pages, setPages] = useState<number[]>([]);
  const [batch, setBatch] = useState<{ items: Delivery[]; next: number | null }>();
  const [revision, setRevision] = useState(0);
  const [error, setError] = useState(false);
  const cursor = pages[pages.length - 1];

  useEffect(() => {
    const controller = new AbortController();
    const params = new URLSearchParams({ limit: '25' });
    if (filter !== 'all') params.set('include_checks', 'false');
    if (filter === 'result' || filter === 'failure') params.set('kind', filter);
    if (cursor) params.set('before', String(cursor));

    const load = async () => {
      try {
        const response = await fetch(inbox + '?' + params, { signal: controller.signal });
        if (!response.ok) throw new Error();
        const data = await response.json();
        if (!Array.isArray(data.items)) throw new Error();
        if (!controller.signal.aborted) {
          setBatch(data);
          setError(false);
        }
      } catch {
        if (!controller.signal.aborted) setError(true);
      }
    };
    setBatch(undefined);
    setError(false);
    void load();
    const timer = window.setInterval(() => {
      if (!document.hidden && !cursor) void load();
    }, 30000);
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [filter, cursor, revision]);

  return <>
    <div className="activity-actions">
      <label>Show
        <select value={filter} onChange={event => { setPages([]); setFilter(event.target.value); }}>
          <option value="">Results and failures</option>
          <option value="result">Results</option><option value="failure">Failures</option>
          <option value="all">All runs, including checks and skips</option>
        </select>
      </label>
      <button className="button button-secondary" onClick={() => setRevision(revision + 1)}>Refresh</button>
    </div>
    {error && <p role="alert">The inbox could not be refreshed. Check your connection to the local server.</p>}
    {!batch && !error && <p role="status">Loading results…</p>}
    {batch && <div className="activity-list">
      {!batch.items.length && <div className="activity-empty">
        <h2>{filter ? 'No matching runs' : 'Your inbox is empty'}</h2>
        <p>Routine results and failures are saved here, even with desktop notifications off.</p>
        {!filter && <p>Choose All runs to see page checks and skipped occurrences.</p>}
        <Link to="/settings#routines">Manage routines</Link>
      </div>}
      {batch.items.map(item => validRef(item.reference) && (
        <Link className="activity-item" to={'/activity/' + item.reference} key={item.reference}>
          <span className={'activity-marker' + (item.read ? '' : ' new')} aria-label={item.read ? 'Read' : 'Unread'} />
          <span className="activity-title"><strong>{item.name}</strong>
            <small>{when(item.finished_at)} · {item.trigger === 'manual' ? 'Manual test' : 'Schedule'}</small>
          </span>
          <span className={'activity-outcome ' + item.kind}>{outcome(item)}</span>
          <span aria-hidden="true">→</span>
        </Link>
      ))}
    </div>}
    <div className="activity-actions">
      {!!pages.length && <button className="button button-secondary" onClick={() => setPages(pages.slice(0, -1))}>Newer runs</button>}
      {batch?.next && <button className="button button-secondary" onClick={() => setPages([...pages, Number(batch.next)])}>Older runs</button>}
    </div>
  </>;
}

export default function Activity() {
  const { reference } = useParams();
  const [usage, setUsage] = useState(false);
  return (
    <section className="page-surface activity-page">
      <header className="page-header">
        <div><p className="section-eyebrow">Local workspace</p><h1>Activity</h1></div>
        <Link className="button button-secondary" to="/settings#routines">Manage routines</Link>
      </header>
      {reference ? <Result key={reference} reference={reference} /> : <>
        <div className="settings-tabs" role="group" aria-label="Activity views">
          <button className={'settings-tab' + (usage ? '' : ' active')} aria-pressed={!usage} onClick={() => setUsage(false)}>Inbox</button>
          <button className={'settings-tab' + (usage ? ' active' : '')} aria-pressed={usage} onClick={() => setUsage(true)}>Usage</button>
        </div>
        {usage ? <UsageReport /> : <Inbox />}
      </>}
    </section>
  );
}
