import React, { FormEvent, useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { currentProfile, Profile } from '../agentProfiles';
import useGetChatSessions, { ChatSession } from '../Hooks/useGetChatSessions';
import './BrowserPanel.css';

const endpoint = '/api/v1/browser-sessions';
const loadFailure = 'Could not verify browser sessions for this agent. Refresh to try again.';

interface Session {
  id: string;
  revision: number;
  origin: string;
  chat_id: number;
  selected: boolean;
  takeover: boolean;
}
interface Status {
  profile: Profile;
  available: boolean;
  package: string | null;
  version: string | null;
  sessions: Session[];
}
interface Preview { session: Session; text: string }
type Action = 'open' | 'select' | 'navigate' | 'snapshot' | 'takeover' | 'resume' | 'stop';
type Run = (action: Action, session?: Session, body?: object) => Promise<boolean>;

function chatLabel(chat: ChatSession) {
  const title = chat.chat_history[0]?.user?.split('--- File:')[0].trim().split('\n')[0];
  return '#' + chat.chat_id + (title ? ' · ' + title.slice(0, 60) : '');
}

function StartSession({ busy, run }: { busy: boolean; run: Run }) {
  const { chatSessions, loading, hasMore, loadMore, error, refreshChatSessions } = useGetChatSessions();
  const [chat, setChat] = useState('');
  const [url, setUrl] = useState('');

  async function open(event: FormEvent) {
    event.preventDefault();
    if (busy || !chat || !url.trim()) return;
    if (await run('open', undefined, { chat_id: Number(chat), url: url.trim() })) setUrl('');
  }

  if (error) return <p role="alert">Could not load saved chats.{' '}
    <button type="button" className="button button-small" onClick={refreshChatSessions}>Try again</button>
  </p>;
  if (!chatSessions.length) return loading ? <p role="status">Loading saved chats…</p> :
    <p><Link to="/chat">Start a chat</Link> and save a turn before opening a browser session.</p>;

  return <form onSubmit={open} className="browser-open">
    <label>Saved chat
      <select className="form-control" required value={chat} onChange={e => setChat(e.target.value)}
        disabled={busy}>
        <option value="">Choose a chat</option>
        {chatSessions.map(item => <option key={item.chat_id} value={item.chat_id}>{chatLabel(item)}</option>)}
      </select>
    </label>
    {hasMore && <button className="button button-small button-secondary" type="button"
      onClick={loadMore} disabled={busy || loading}>Older chats</button>}
    <label>Public HTTPS page
      <input className="form-control" required type="url" value={url} disabled={busy} autoComplete="off"
        placeholder="https://example.org/page" maxLength={2048} onChange={e => setUrl(e.target.value)} />
    </label>
    <button type="submit" className="button" disabled={busy || !chat || !url.trim()}>Open and select</button>
  </form>;
}

interface SessionProps { session: Session; busy: boolean; run: Run; preview: Preview | null }

function SessionRow({ session, busy, run, preview }: SessionProps) {
  const [url, setUrl] = useState('');
  const heading = 'browser-' + session.id;
  const snapshot = preview?.session.id === session.id && preview.session.revision === session.revision;
  function navigate(event: FormEvent) {
    event.preventDefault();
    if (!busy && url.trim()) void run('navigate', session, { url: url.trim() });
  }
  return <article aria-labelledby={heading} className="browser-session">
    <header>
      <h3 id={heading}>{session.origin} <small>· {session.id.slice(0, 6)}</small></h3>
      <Link to={'/chat/' + session.chat_id}>Chat #{session.chat_id}</Link>
      {session.selected && <strong>Selected for chat</strong>}
    </header>
    {session.takeover ? <p role="status">
      You have control. Geist cannot read or navigate this window until you resume.
      Keep the reader page open so Geist can verify it on resume.
    </p> : <form onSubmit={navigate} className="browser-open">
      <label>Another page on {session.origin}
        <input className="form-control" type="url" required autoComplete="off" placeholder={session.origin + '/'}
          value={url} disabled={busy} maxLength={2048} onChange={e => setUrl(e.target.value)} />
      </label>
      <button type="submit" className="button button-secondary" disabled={!url.trim() || busy}>Open page</button>
    </form>}
    <div className="browser-actions">
      {!session.takeover && <>
        {!session.selected && <button className="button button-small" disabled={busy}
          onClick={() => run('select', session)}>Select for chat</button>}
        <button className="button button-small button-secondary" disabled={busy}
          onClick={() => run('snapshot', session)}>Preview text</button>
      </>}
      <button className="button button-small" disabled={busy}
        onClick={() => run(session.takeover ? 'resume' : 'takeover', session)}>
        {session.takeover ? 'Resume' : 'Take over'}
      </button>
      <button className="button button-secondary button-small" disabled={busy}
        onClick={() => run('stop', session)}>Stop</button>
    </div>
    {!session.takeover && snapshot && <aside className="browser-preview" aria-label="Untrusted page text">
      <strong>Untrusted page text</strong>
      <p dir="auto">{preview.text}</p>
    </aside>}
  </article>;
}

export default function BrowserPanel() {
  const [status, setStatus] = useState<Status | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [busy, setBusy] = useState(false);
  const [loadError, setLoadError] = useState('');
  const [error, setError] = useState('');
  const requests = useRef({ version: 0, acting: false }).current;
  const active = Boolean(status?.sessions.length);

  const refresh = useCallback(async () => {
    if (requests.acting) return;
    const ticket = ++requests.version;
    try {
      const response = await fetch(endpoint, { cache: 'no-store' });
      if (!response.ok) throw new Error();
      const data: Status = await response.json();
      if (data.profile.key !== currentProfile() || !Array.isArray(data.sessions)) throw new Error();
      if (ticket !== requests.version) return;
      setStatus(data);
      setPreview(previous => previous && data.sessions.some(s =>
        s.id === previous.session.id && s.revision === previous.session.revision && !s.takeover)
        ? previous : null);
      setLoadError('');
    } catch {
      if (ticket !== requests.version) return;
      setPreview(null);
      setStatus(null);
      setLoadError(loadFailure);
    }
  }, [requests]);

  useEffect(() => {
    void refresh();
    return () => { requests.version++; };
  }, [refresh, requests]);
  useEffect(() => {
    if (!active || busy) return;
    // Metadata only. A tray stop must also invalidate any in-panel preview.
    const timer = window.setInterval(refresh, 5000);
    return () => window.clearInterval(timer);
  }, [active, busy, refresh]);

  const run: Run = async (action, session, body) => {
    if (busy || requests.acting || status?.profile.key !== currentProfile()) return false;
    requests.acting = true;
    const ticket = ++requests.version;
    setBusy(true);
    setError('');
    setPreview(null);
    try {
      const path = session ? '/' + session.id + (action === 'stop' ? '' : '/' + action) : '';
      const response = await fetch(endpoint + path, {
        method: action === 'stop' ? 'DELETE' : 'POST',
        cache: 'no-store',
        ...(body ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}),
      });
      const data = response.status === 204 ? null : await response.json();
      if (ticket !== requests.version) return false;
      if (!response.ok) {
        setError(typeof data?.detail === 'string' ? data.detail : 'Check the page address and selected chat.');
        return false;
      }
      if (action === 'snapshot' && session && data.untrusted === true && data.origin === session.origin &&
          typeof data.text === 'string') setPreview({ session, text: data.text });
      return true;
    } catch {
      if (ticket === requests.version) setError('The browser request could not be completed. Check the session before retrying.');
      return false;
    } finally {
      requests.acting = false;
      if (ticket === requests.version) {
        await refresh();
        setBusy(false);
      }
    }
  };

  return <section className="agent-card browser-panel" aria-labelledby="browser-heading">
    <header>
      <h2 id="browser-heading">Browser sessions</h2>
      <button className="button button-secondary button-small" disabled={busy} onClick={refresh}>Refresh</button>
    </header>
    {loadError && <p role="alert">{loadError}</p>}
    {!status && !loadError && <p role="status">Checking the local runtime…</p>}
    {status && <>
      <p><strong>{status.profile.name}</strong> · {status.sessions.length} active
        {status.available && <> · {status.package} {status.version}</>}</p>
      {status.available ? <>
        <p>Open public text in a temporary, isolated window. Use an address without sign-in details,
          a query or a fragment. Each window stays on one site. Stop closes it and clears its session.</p>
        <StartSession busy={busy} run={run} />
      </> : <p role="status">The local Playwright runtime is unavailable. Configure the pinned MCP package,
        Node.js and Chromium in the desktop host before opening a session.</p>}
      {status.sessions.length > 0 && <p>
        Ask the selected chat to read the page with <code>browser.snapshot</code>. Each read needs your
        approval to share page text with the chat model. Preview text stays here.
      </p>}
      {busy && <p role="status">Updating browser session…</p>}
      {error && <p role="alert">{error}</p>}
      {status.sessions.map(session => <SessionRow key={session.id + ':' + session.revision}
        session={session} busy={busy} preview={preview} run={run} />)}
    </>}
  </section>;
}
