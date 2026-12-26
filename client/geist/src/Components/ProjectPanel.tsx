import { useCallback, useEffect, useState } from 'react';
import useGetChatSessions from '../Hooks/useGetChatSessions';
import './ProjectPanel.css';

interface Guidance {
  directory: string;
  files: { path: string; text: string; omitted: number }[];
  skipped: string[];
  revision: string;
  trusted: boolean;
  last_used: string[];
}

interface ProcessInfo {
  handle: string;
  state: string;
  exit_code: number | null;
  elapsed_seconds: number;
  lifetime_seconds: number;
  truncated: boolean;
  output?: string;
}

interface Project {
  workspace_root: string | null;
  root_key: string;
  source: string;
  backend: string | null;
  processes: ProcessInfo[];
  guidance?: Guidance;
  paths?: string[];
  retain?: number;
  checkpoints?: { id: string; created_at: string; active: boolean }[];
}

interface Impact {
  revision: string;
  files: { path: string; status: 'unchanged' | 'restorable' | 'conflict'; restore_bytes: number }[];
}

const base = '/api/v1/workspace';
const secondary = 'button button-secondary';
const primary = 'button button-primary';

async function request<T>(url: string, method = 'GET', body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, {
    method, signal, cache: 'no-store',
    ...(body === undefined ? {} : {
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    }),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'Could not load the project. Refresh and try again.');
  }
  return data;
}

type Action = (work: () => Promise<string | void>, reload?: boolean) => Promise<void>;
type Controls = { project: Project; url: string; perform: Action };

function GuidanceReview({ project, url, perform }: Controls) {
  const [review, setReview] = useState(project.guidance!);
  const [directory, setDirectory] = useState(review.directory);
  const changed = directory.trim() !== review.directory;
  const reviewFiles = () => perform(async () => {
    setReview(await request<Guidance>(url + '/guidance?directory=' + encodeURIComponent(directory.trim())));
  });
  const setTrust = (trust: boolean) => perform(async () => {
    await request(url + '/guidance', 'PUT', {
      root_key: project.root_key, directory: review.directory, revision: trust ? review.revision : null,
    });
    return trust ? 'Reviewed guidance enabled for this chat.' : 'Guidance disabled.';
  }, true);
  return <>
    <h3>Project instructions</h3>
    <p>Geist reads AGENTS.md from the workspace down to this folder. It uses CLAUDE.md where AGENTS.md is missing. The closest file takes precedence in its own folder.</p>
    <div className="project-row">
      <label>Relative folder
        <input placeholder="Leave blank for the workspace root" value={directory} maxLength={400}
          onChange={event => setDirectory(event.target.value)} />
      </label>
      <button type="button" className={secondary} onClick={reviewFiles}>Review files</button>
    </div>
    <p>Last used in this chat · {project.guidance?.last_used.join(', ') || 'None'}</p>
    {!changed && <>
      {review.files.length === 0 && <p>No eligible instructions found in this folder or its parents.</p>}
      {review.files.map(item => <details key={item.path}>
        <summary>{item.path}{item.omitted > 0 && ' · ' + item.omitted.toLocaleString() + ' characters omitted'}</summary>
        <pre>{item.text || 'No text included'}</pre>
      </details>)}
      {review.skipped.length > 0 && <p>Excluded unreadable or sensitive files · {review.skipped.join(', ')}</p>}
      {!!review.files.length && <p>Up to 4,000 characters per file and 12,000 total, closest first. Trusted text goes to the selected chat model, including online providers. It cannot grant tool permissions. Changes require a new review.</p>}
      {review.trusted && <strong className="project-ready">Trusted for this chat</strong>}
    </>}
    <div className="project-row">
      {!changed && !review.trusted && review.files.some(item => item.text) &&
        <button type="button" className={primary} onClick={() => setTrust(true)}>Trust reviewed files</button>}
      {project.guidance?.trusted &&
        <button type="button" className={secondary} onClick={() => setTrust(false)}>Stop using guidance</button>}
    </div>
  </>;
}

function Checkpoints({ project, url, perform }: Controls) {
  const [files, setFiles] = useState((project.paths || []).join('\n'));
  const [retain, setRetain] = useState(String(project.retain || 5));
  const [preview, setPreview] = useState<(Impact & { id: string }) | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const paths = files.split(/\r?\n/).map(item => item.trim()).filter(Boolean);
  const checkpoints = project.checkpoints || [];
  const configure = (list: string[]) => perform(async () => {
    if (Number(retain) < checkpoints.length && !window.confirm('Remove older checkpoints beyond this limit?')) return;
    await request(url + '/coverage', 'PUT', { root_key: project.root_key, paths: list, retain: Number(retain) });
    return list.length ? 'Checkpoint settings saved.' : 'New checkpoints disabled.';
  }, true);
  const inspect = (id: string) => perform(async () => {
    setPreview(null);
    setSelected([]);
    setPreview({ ...await request<Impact>(url + '/checkpoints/' + id), id });
  });
  const restore = () => {
    if (!preview || !selected.length || !window.confirm('Replace these working files with their earlier contents?\n\n' + selected.join('\n'))) return;
    perform(async () => {
      await request(url + '/checkpoints/' + preview.id + '/restore', 'POST', {
        root_key: project.root_key, revision: preview.revision, paths: selected,
      });
      return 'Restored ' + selected.length + ' selected file(s).';
    }, true);
  };
  const clear = () => {
    if (!window.confirm('Permanently delete the saved checkpoints for this workspace and chat?')) return;
    perform(async () => {
      await request(url + '/checkpoints', 'DELETE', { root_key: project.root_key });
      return 'Checkpoint history deleted.';
    }, true);
  };
  return <>
    <h3>Working file checkpoints</h3>
    <p>Before a tool-enabled chat turn, save local copies of these Git-tracked UTF-8 files. Restore applies to verified file tool edits. Terminal commands, background jobs and other changes may appear as conflicts.</p>
    <p>Choose up to 16 files, 128 KiB each and 1 MiB total. Hidden, ignored, linked and credential-like files are excluded. Leave out anything confidential.</p>
    <label>Relative paths, one per line
      <textarea rows={4} placeholder={'src/app.py\nREADME.md'} value={files} onChange={event => setFiles(event.target.value)} />
    </label>
    <div className="project-row">
      <label>Checkpoints to keep
        <input type="number" min="1" max="20" value={retain} onChange={event => setRetain(event.target.value)} />
      </label>
      <button type="button" className={primary}
        disabled={!paths.length || paths.length > 16 || !Number.isInteger(Number(retain)) || Number(retain) < 1 || Number(retain) > 20}
        onClick={() => configure(paths)}>{project.paths?.length ? 'Save coverage' : 'Enable checkpoints'}</button>
      {!!project.paths?.length && <button type="button" className={secondary} onClick={() => configure([])}>Disable checkpoints</button>}
    </div>
    <h3>Saved checkpoints</h3>
    {!checkpoints.length && <p>No covered edits saved yet.</p>}
    {checkpoints.map(item => <div key={item.id} className="project-item">
      <time dateTime={item.created_at}>{new Date(item.created_at).toLocaleString()}</time>
      <button type="button" className={secondary} disabled={item.active} onClick={() => inspect(item.id)}>
        {item.active ? 'Turn in progress' : 'Preview restore'}
      </button>
    </div>)}
    {preview && <div className="project-impact">
      <h3>Restore preview</h3>
      <p>Only selected files will be replaced. A conflict means the file changed separately or is no longer eligible.</p>
      {preview.files.map(file => <label className="project-check" key={file.path}>
        <input type="checkbox" disabled={file.status !== 'restorable'} checked={selected.includes(file.path)}
          onChange={event => setSelected(event.target.checked ? [...selected, file.path] : selected.filter(name => name !== file.path))} />
        <span>{file.path}</span>
        <small>{file.status === 'restorable' ? file.restore_bytes.toLocaleString() + ' bytes to restore' : file.status}</small>
      </label>)}
      <button type="button" className={primary} disabled={!selected.length} onClick={restore}>Restore selected ({selected.length})</button>
    </div>}
    {!!checkpoints.length && <button type="button" className={secondary} onClick={clear}>Delete checkpoint history</button>}
  </>;
}

function Terminals({ project, url, perform }: Controls) {
  const [jobs, setJobs] = useState(project.processes);
  const [job, setJob] = useState<ProcessInfo | null>(null);
  const [line, setLine] = useState('');
  const [pollError, setPollError] = useState(false);
  const endpoint = url + '/processes';
  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setInterval(() => {
      request<ProcessInfo[]>(endpoint, 'GET', undefined, controller.signal)
        .then(items => { setJobs(items); setPollError(false); })
        .catch(() => { if (!controller.signal.aborted) setPollError(true); });
    }, 3000);
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [endpoint]);

  const show = (handle: string, wait = 0) => perform(async () => {
    if (job?.handle !== handle) { setLine(''); setJob(null); }
    setJob(await request<ProcessInfo>(endpoint + '/' + handle + '?wait=' + wait));
  });
  const input = (eof: boolean) => {
    if (!job || !window.confirm(eof ? 'Close input to this process?' : 'Send this line to the running process?\n\n' + line)) return;
    perform(async () => {
      setJob(await request<ProcessInfo>(endpoint + '/' + job.handle + '/input', 'POST', {
        text: eof ? '' : line + '\n', eof, confirmed: true,
      }));
      setLine('');
      return eof ? 'Input closed.' : 'Input sent. Refresh output to see the reply.';
    });
  };
  const stop = () => {
    if (!job || !window.confirm('Stop this process and its children?')) return;
    perform(async () => {
      const result = await request<ProcessInfo>(endpoint + '/' + job.handle + '/terminate', 'POST');
      setJob(result);
      setJobs(items => items.map(item => item.handle === result.handle ? result : item));
    });
  };
  return <>
    <h3>Managed terminals</h3>
    {project.backend
      ? <p>Backend · {project.backend}. Ask this chat to start a managed terminal and approve the command. Input may run commands. Never send credentials.</p>
      : <p>Managed terminals are unavailable with this workspace or backend. Check terminal permissions and the configured sandbox.</p>}
    <p>Jobs stop on cancellation of the starting turn, workspace changes, chat deletion, the time limit or app shutdown. Restarting Geist clears handles and logs.</p>
    {pollError && <p role="alert">Process status could not be refreshed.</p>}
    {!jobs.length && <p>No processes in this chat.</p>}
    {jobs.map(item => <div key={item.handle} className="project-item">
      <span>{item.handle.slice(0, 8)} · {item.state} · {item.elapsed_seconds}s / {item.lifetime_seconds}s</span>
      <button type="button" className={secondary} onClick={() => show(item.handle)}>View output</button>
    </div>)}
    {job && <div className="project-impact">
      <strong>{job.handle.slice(0, 8)} · {job.state}{job.exit_code !== null && ' · exit ' + job.exit_code}</strong>
      {job.truncated && <p>Showing the most recent 12,000 bytes.</p>}
      <pre>{job.output || 'No output yet.'}</pre>
      <div className="project-row">
        <button type="button" className={secondary} onClick={() => show(job.handle)}>Refresh output</button>
        {job.state === 'running' && <>
          <button type="button" className={secondary} onClick={() => show(job.handle, 5)}>Wait 5 seconds</button>
          <button type="button" className={secondary} onClick={stop}>Stop process</button>
        </>}
      </div>
      {job.state === 'running' && <div className="project-row">
        <label>Process input
          <input value={line} autoComplete="off" maxLength={4095} onChange={event => setLine(event.target.value)} />
        </label>
        <button type="button" className={primary} onClick={() => input(false)}>Send line</button>
        <button type="button" className={secondary} onClick={() => input(true)}>Close input</button>
      </div>}
    </div>}
  </>;
}

function Workspace({ chatId }: { chatId: number }) {
  const [project, setProject] = useState<Project | null>(null);
  const [root, setRoot] = useState('');
  const [tab, setTab] = useState('Guidance');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [version, setVersion] = useState(0);
  const url = base + '/projects/' + chatId;
  const load = useCallback(async (signal?: AbortSignal) => {
    const next = await request<Project>(url, 'GET', undefined, signal);
    setProject(next);
    setRoot(next.workspace_root || '');
    setVersion(value => value + 1);
  }, [url]);
  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal).catch(reason => { if (!controller.signal.aborted) setError(reason.message); });
    return () => controller.abort();
  }, [load]);
  const perform: Action = async (work, reload = false) => {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const result = await work();
      if (reload) await load();
      setNotice(result || '');
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The project operation failed.');
    } finally {
      setBusy(false);
    }
  };
  const bind = (path: string | null) => perform(async () => {
    await request(base, 'PUT', { chat_id: chatId, workspace_root: path });
    return 'Workspace updated.';
  }, true);
  const controls = project && { project, url, perform };
  return <>
    {error && <p role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
    {!project && (error ? <button type="button" className={secondary} onClick={() => perform(load)}>Retry</button> : <p>Loading workspace…</p>)}
    {controls && <fieldset disabled={busy} aria-busy={busy} key={version}>
      <div className="project-row">
        <label>Workspace folder
          <input value={root} maxLength={2048} placeholder="Absolute folder path" onChange={event => setRoot(event.target.value)} />
        </label>
        <button type="button" className={secondary} disabled={!root.trim() || root.trim() === project?.workspace_root} onClick={() => bind(root.trim())}>Set folder</button>
        {project?.source === 'chat' && <button type="button" className={secondary} onClick={() => bind(null)}>Use default</button>}
        <button type="button" className={secondary} onClick={() => perform(load)}>Refresh</button>
      </div>
      {project?.workspace_root && <p>Active folder · {project.workspace_root}</p>}
      <div className="project-switch" role="group" aria-label="Project tools">
        {['Guidance', 'Checkpoints', 'Terminals'].map(name =>
          <button type="button" key={name} aria-pressed={name === tab} onClick={() => { setTab(name); setNotice(''); setError(''); }}>{name}</button>)}
      </div>
      {tab === 'Terminals' ? <Terminals {...controls} />
        : !project?.workspace_root ? <p>Set a workspace folder to manage this chat’s project files.</p>
          : tab === 'Guidance' ? <GuidanceReview {...controls} /> : <Checkpoints {...controls} />}
    </fieldset>}
  </>;
}

export default function ProjectPanel() {
  const { chatSessions, loading, error, loadMore, hasMore } = useGetChatSessions();
  const [chat, setChat] = useState('');
  return <section className="project-panel" aria-label="Project controls">
    <h2>Project controls</h2>
    <p>Choose a saved chat to manage its workspace and running processes on this device.</p>
    {error && <p role="alert">{error}</p>}
    <div className="project-row">
      <label>Saved chat
        <select value={chat} onChange={event => setChat(event.target.value)}>
          <option value="">Choose a chat</option>
          {chatSessions.map(item => <option key={item.chat_id} value={item.chat_id}>
            #{item.chat_id} · {item.chat_history[0]?.user?.slice(0, 75) || new Date(item.create_date).toLocaleString()}
          </option>)}
        </select>
      </label>
      {hasMore && <button type="button" className={secondary} disabled={loading} onClick={loadMore}>Load more chats</button>}
    </div>
    {!loading && !error && !chatSessions.length && <p>Start a chat first. Controls are available after the first saved turn.</p>}
    {chat && <Workspace key={chat} chatId={Number(chat)} />}
  </section>;
}
