import React, { useEffect, useRef, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import useGetChatSessions from '../Hooks/useGetChatSessions';
import './ReviewPanel.css';

interface Options {
  sources: { key: string; label: string; text: string; truncated: boolean }[];
  routes: { key: string; mode: 'local' | 'online'; provider: string; model: string }[];
  tools: string[];
  root: string | null;
}

interface Report {
  question: string; summary: string; evidence: string; source: string;
  findings: { severity: string; detail: string; quote: string; source: string; recommendation: string }[];
}

interface Update {
  event: 'started' | 'progress' | 'cancelled' | 'error' | 'result';
  run_id: string; parallelism: number; completed: number; reports: Report[]; message: string; reason?: string;
}

async function readUpdates(response: Response, receive: (value: Update) => void) {
  if (!response.ok) {
    const error = (await response.json()).detail;
    throw new Error(typeof error === 'string' ? error : 'Check the review selection.');
  }
  if (!response.body) throw new Error('This browser cannot stream a review.');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      pending += decoder.decode(value, { stream: !done });
      const lines = pending.split('\n');
      pending = lines.pop() ?? '';
      for (const line of lines) {
        if (!line) continue;
        const update: Update = JSON.parse(line);
        receive(update);
        if (['result', 'cancelled', 'error'].includes(update.event)) return;
      }
      if (done) throw new Error('Review interrupted. Check the chat for a saved result before trying again.');
    }
  } finally {
    reader.releaseLock();
  }
}

function cancel(run: { controller: AbortController; id?: string }) {
  if (run.id && /^[a-f0-9]{32}$/.test(run.id)) {
    void fetch('/agent/runs/' + run.id + '/cancel', { method: 'POST', keepalive: true }).catch(() => {});
  }
  run.controller.abort();
}

function toggle(values: string[], key: string) {
  return values.includes(key) ? values.filter(value => value !== key) : [...values, key];
}

function ReviewForm({ chat, running, setRunning }: { chat: string; running: boolean; setRunning: (value: boolean) => void }) {
  const endpoint = '/api/v1/reviews/' + chat;
  const [options, setOptions] = useState<Options>();
  const [route, setRoute] = useState('');
  const [sources, setSources] = useState<string[]>([]);
  const [tools, setTools] = useState<string[]>([]);
  const [questions, setQuestions] = useState(['Check this answer for factual errors and unsupported assumptions.']);
  const [seconds, setSeconds] = useState(120);
  const [parallel, setParallel] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [reports, setReports] = useState<Report[]>([]);
  const active = useRef<{ controller: AbortController; id?: string }>();
  const model = options?.routes.find(item => item.key === route);
  const online = model?.mode === 'online';
  const length = options?.sources.filter(item => sources.includes(item.key)).reduce((sum, item) => sum + item.text.length, 0) ?? 0;

  useEffect(() => {
    const controller = new AbortController();
    fetch(endpoint, { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error();
      const data: Options = await response.json();
      if (controller.signal.aborted) return;
      setOptions(data);
      setRoute(data.routes[0]?.key ?? '');
      setSources(data.sources.slice(-1).map(item => item.key));
    }).catch(() => {
      if (!controller.signal.aborted) setError('Could not load this chat for review.');
    });
    return () => {
      controller.abort();
      if (active.current) cancel(active.current);
    };
  }, [endpoint]);

  async function start(event: React.FormEvent) {
    event.preventDefault();
    if (!model || active.current || (online && !confirmed)) return;
    const controller = new AbortController();
    active.current = { controller };
    setRunning(true);
    setStatus('Starting review…');
    setReports([]);
    setError('');
    try {
      const response = await fetch(endpoint, {
        method: 'POST', signal: controller.signal, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sources, tools, questions, route, timeout_seconds: seconds, parallel: online && parallel,
          root: tools.some(tool => tool.startsWith('workspace.')) ? options?.root : null,
          confirm_online: online && confirmed,
        }),
      });
      await readUpdates(response, update => {
        if (controller.signal.aborted) return;
        if (update.event === 'started' && active.current) {
          active.current.id = update.run_id;
          setStatus(update.parallelism > 1 ? 'Running up to two reviews at once…' : 'Reviewing one question at a time…');
        } else if (update.event === 'progress') {
          setStatus(update.completed + ' of ' + questions.length + ' complete');
        } else if (update.event === 'result') {
          setReports(update.reports);
          setStatus('Review saved to this chat.');
        } else if (update.event === 'error') {
          setError(update.message);
          setStatus('');
        } else if (update.event === 'cancelled') {
          setStatus(update.reason === 'deadline' ? 'Time limit reached.' : 'Review stopped.');
        }
      });
    } catch (reason) {
      if (!controller.signal.aborted) {
        setStatus('');
        setError(reason instanceof Error ? reason.message : 'Review interrupted. Check the chat before retrying.');
      }
    } finally {
      active.current = undefined;
      setRunning(false);
      setConfirmed(false);
    }
  }

  return <>
    {options && <form onSubmit={start} className="review-form">
      <fieldset disabled={running} onChange={() => setConfirmed(false)}>
        <legend>Visible excerpts</legend>
        <p>Select up to 8 excerpts and 16,000 characters. Only the displayed text is included. Attachments and tool history stay out.</p>
        <div className="review-excerpts">
          {[...options.sources].reverse().map(item => <label key={item.key}>
            <input type="checkbox" checked={sources.includes(item.key)}
              onChange={() => setSources(toggle(sources, item.key))} />
            <span><strong>{item.label}{item.truncated && ' · excerpt'}</strong>{item.text}</span>
          </label>)}
          {!options.sources.length && <p>This chat has no eligible text. Sensitive or unfinished turns are excluded.</p>}
        </div>
        <small>{sources.length} selected · {length.toLocaleString()} characters</small>
        <div className="review-row">
          <label>Reviewer model
            <select className="form-control" value={route} onChange={event => setRoute(event.target.value)}>
              {options.routes.map(item => <option key={item.key} value={item.key}>{item.model} · {item.provider}</option>)}
            </select>
          </label>
          <label>Time limit in seconds
            <input type="number" className="form-control" value={seconds} required min={5} max={600}
              onChange={event => setSeconds(Number(event.target.value))} />
          </label>
        </div>
        {options.tools.length > 0 && <details>
          <summary>Allow read-only tools ({tools.length})</summary>
          {options.root && <p>Project · {options.root}</p>}
          {options.tools.map(tool => <label key={tool} className="review-option">
            <input type="checkbox" checked={tools.includes(tool)} onChange={() => setTools(toggle(tools, tool))} />
            {tool}
          </label>)}
        </details>}
        {questions.map((question, index) => <label key={index}>Question {index + 1}
          <textarea className="form-control" required maxLength={800} value={question}
            onChange={event => setQuestions(questions.map((value, i) => index === i ? event.target.value : value))}/>
        </label>)}
        <div className="review-row">
          {questions.length < 3 && <button className="button button-secondary button-small" type="button"
            onClick={() => setQuestions([...questions, ''])}>Add a question</button>}
          {questions.length > 1 && <button className="button button-secondary button-small" type="button"
            onClick={() => setQuestions(questions.slice(0, -1))}>Remove last question</button>}
        </div>
        {questions.length > 1 && (online ? <label className="review-option"><input type="checkbox" checked={parallel}
          onChange={event => setParallel(event.target.checked)}/>Run up to two questions at once</label>
          : <p>Local questions run one at a time to limit memory use.</p>)}
      </fieldset>
      {online && <label className="review-option">
        <input type="checkbox" disabled={running} checked={confirmed} onChange={event => setConfirmed(event.target.checked)} />
        Send questions, selected excerpts and allowed tool results to {model?.provider} for this review
      </label>}
      {running ? <button type="button" className="button button-secondary" onClick={() => {
        if (active.current) cancel(active.current);
        setStatus('Stop requested. Check the chat for any completed review.');
      }}>Stop review</button> :
      <button className="button" type="submit" disabled={!model || (online && !confirmed) || sources.length === 0 || sources.length > 8 || length > 16000 || questions.some(q => !q.trim())}>
        Review and save to chat
      </button>}
    </form>}
    {status && <p role="status">{status}</p>}
    {error && <p role="alert">{error}</p>}
    {reports.map(item => <article key={item.question} className="review-result">
      <h3>{item.question}</h3><p>{item.summary}</p>
      <blockquote>“{item.evidence}” <cite>{item.source}</cite></blockquote>
      {item.findings.map((finding, index) => <div key={index}>
        <strong>{finding.severity} · {finding.detail}</strong>
        <blockquote>“{finding.quote}” <cite>{finding.source}</cite></blockquote>
        <p>{finding.recommendation}</p>
      </div>)}
    </article>)}
    {!running && <Link to={'/chat/' + chat}>Open conversation</Link>}
  </>;
}

export default function ReviewPanel() {
  const requested = new URLSearchParams(useLocation().search).get('chat') ?? '';
  const [chat, setChat] = useState(/^\d+$/.test(requested) ? requested : '');
  const [running, setRunning] = useState(false);
  const { chatSessions, loading, error, hasMore, loadMore } = useGetChatSessions();
  return <section className="agent-card">
    <h2>Independent review</h2>
    <p>Give a fresh reviewer selected text from a saved chat. Each question has a four-turn limit and up to three read-only calls. The report includes supporting quotes and is added to that chat.</p>
    <div className="review-row">
      <label>Saved chat
        <select className="form-control" disabled={running} value={chat} onChange={event => setChat(event.target.value)}>
          <option value="">Choose a conversation</option>
          {chat && !chatSessions.some(c => String(c.chat_id) === chat) && <option value={chat}>Chat {chat}</option>}
          {chatSessions.map(c => <option key={c.chat_id} value={c.chat_id}>Chat {c.chat_id} · {new Date(c.create_date).toLocaleDateString()}</option>)}
        </select>
      </label>
      {hasMore && <button className="button button-secondary" disabled={running || loading} onClick={loadMore}>Load earlier chats</button>}
    </div>
    {error && <p role="alert">{error}</p>}
    {chat && <ReviewForm key={chat} chat={chat} running={running} setRunning={setRunning} />}
  </section>;
}
