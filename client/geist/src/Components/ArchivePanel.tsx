import { useEffect, useState } from 'react';
import { Profile, switchProfile } from '../agentProfiles';
import './ArchivePanel.css';

const api = '/api/v1/agent-archives/';
const limit = 4 * 1024 * 1024;
const primary = 'button button-primary';
const secondary = 'button button-secondary';

interface ChatSummary {
  created_at: string | null;
  private: boolean;
  local_only: boolean;
}
interface SkillSummary { name: string; versions: number }
interface Catalog {
  chats: (ChatSummary & { id: number })[];
  skills: (SkillSummary & { id: string })[];
  routines: { id: number; name: string; skill: string | null; predecessor: number | null }[];
  more: boolean;
  privacy_mode: string;
}
interface Selection { chats: number[]; skills: string[]; routines: number[]; settings: boolean }
interface Preview {
  receipt: string;
  privacy_mode: string;
  settings: { default_agent_type: string; default_local_model: string; default_online_model: string } | null;
  chats: (ChatSummary & { turns: number })[];
  skills: SkillSummary[];
  routines: { name: string; page: string | null; skill: number | null; predecessor: number | null }[];
  omitted: number;
}

function privacy(mode: string) {
  return mode === 'local_only' ? 'Local only' : mode === 'strict_zdr' ? 'Strict zero data retention' : 'Standard';
}

function countLabel(value: number, label: string) {
  return value + ' ' + label + (value === 1 ? '' : 's');
}

function chatLabel(chat: ChatSummary) {
  return [
    chat.created_at ? new Date(chat.created_at).toLocaleString() : 'Undated chat',
    chat.private && 'Private', chat.local_only && 'Local only',
  ].filter(Boolean).join(' · ');
}

async function request(path: string, body?: BodyInit, signal?: AbortSignal) {
  const response = await fetch(api + path, {
    method: body ? 'POST' : 'GET', signal, cache: 'no-store',
    ...(body ? { headers: { 'Content-Type': 'application/json' }, body } : {}),
  });
  if (!response.ok) {
    const failure = await response.json().catch(() => null);
    throw new Error(typeof failure?.detail === 'string' ? failure.detail : 'Backup unavailable. Check local access and try again.');
  }
  return response;
}

function download(file: Blob) {
  if (!file.size || file.size > limit) throw new Error('The backup size is invalid.');
  const href = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = href;
  link.download = 'geist-agent-v1.json';
  document.body.appendChild(link);
  try {
    link.click();
  } finally {
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(href), 0);
  }
}

function toggle<T>(items: T[], id: T) {
  return items.includes(id) ? items.filter(value => value !== id) : [...items, id];
}

function Choices<T extends string | number>({ legend, items, selected, onSelect }: {
  legend: string;
  items: { id: T; label: string }[];
  selected: T[];
  onSelect: (items: T[]) => void;
}) {
  return <fieldset className="archive-choices">
    <legend>{legend} · {selected.length} selected</legend>
    {!items.length && <p>None available</p>}
    {items.map(item => <label key={item.id}>
      <input type="checkbox" checked={selected.includes(item.id)}
        disabled={!selected.includes(item.id) && selected.length >= 100}
        onChange={() => onSelect(toggle(selected, item.id))} />
      <span>{item.label}</span>
    </label>)}
  </fieldset>;
}

function Progress({ message }: { message: string }) {
  return <div role="status" className="archive-progress">
    {message}<progress aria-label={message} />
  </div>;
}

function Backup() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<Selection>({ chats: [], skills: [], routines: [], settings: false });
  const [progress, setProgress] = useState('Loading saved items…');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setProgress('Loading saved items…');
    setError('');
    request('?page=' + page, undefined, controller.signal)
      .then(response => response.json())
      .then((data: Catalog) => {
        if (controller.signal.aborted) return;
        setCatalog(old => old && page > 1 ? {
          ...data, chats: [...old.chats, ...data.chats], skills: [...old.skills, ...data.skills],
          routines: [...old.routines, ...data.routines],
        } : data);
      })
      .catch(reason => { if (!controller.signal.aborted) setError(reason.message); })
      .finally(() => { if (!controller.signal.aborted) setProgress(''); });
    return () => controller.abort();
  }, [page, retry]);

  const choose = (items: Partial<Selection>) => {
    setSelected({ ...selected, ...items });
    setError('');
    setNotice('');
  };
  const missing = catalog?.routines.filter(row => selected.routines.includes(row.id) && (
    (row.skill && !selected.skills.includes(row.skill)) ||
    (row.predecessor && !selected.routines.includes(row.predecessor))
  ));
  const count = selected.chats.length + selected.skills.length + selected.routines.length + Number(selected.settings);

  const save = async () => {
    if (!window.confirm('Download these items as a readable JSON file? Keep the file somewhere private.')) return;
    setProgress('Preparing selected items…');
    setError('');
    setNotice('');
    try {
      const response = await request('export', JSON.stringify(selected));
      setProgress('Preparing the local download…');
      const file = await response.blob();
      download(file);
      setNotice('Download requested · ' + Math.ceil(file.size / 1024).toLocaleString() + ' KiB. Keep the file private.');
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not download the backup.');
    } finally {
      setProgress('');
    }
  };
  return <>
    <p>Choose up to 100 items per group. The 4 MiB JSON file is readable by anyone who can open it. Save it to a private folder.</p>
    {catalog && <fieldset className="archive-fields" disabled={!!progress}>
      <div className="archive-grid">
        <Choices legend="Saved chats" selected={selected.chats}
          items={catalog.chats.map(item => ({ id: item.id, label: '#' + item.id + ' · ' + chatLabel(item) }))}
          onSelect={chats => choose({ chats })} />
        <Choices legend="Skills" selected={selected.skills}
          items={catalog.skills.map(item => ({ id: item.id, label: item.name + ' · ' + countLabel(item.versions, 'version') }))}
          onSelect={skills => choose({ skills })} />
        <Choices legend="Routines" selected={selected.routines}
          items={catalog.routines.map(item => ({
            id: item.id,
            label: ['#' + item.id + ' · ' + item.name,
              item.skill && 'Needs ' + (catalog.skills.find(skill => skill.id === item.skill)?.name || 'a linked skill'),
              item.predecessor && 'Needs routine #' + item.predecessor,
            ].filter(Boolean).join(' · '),
          }))}
          onSelect={routines => choose({ routines })} />
      </div>
      {catalog.more && <button type="button" className={secondary} onClick={() => setPage(value => value + 1)}>Load more items</button>}
      <label className="archive-option">
        <input type="checkbox" checked={selected.settings} onChange={event => choose({ settings: event.target.checked })} />
        Include model, generation and chat preferences
      </label>
      <p>Privacy mode is always included · {privacy(catalog.privacy_mode)}. Only completed chat text is copied. Detected sensitive messages are replaced. Incognito chats and turns excluded from context are omitted.</p>
      {!!missing?.length && <p role="alert">Select the required skills and earlier routines for {missing.map(row => row.name).join(', ')}. Load more items if needed.</p>}
      <button type="button" className={primary} disabled={!count || !!missing?.length} onClick={save}>Download backup ({count})</button>
    </fieldset>}
    {progress && <Progress message={progress} />}
    {error && <p role="alert">{error} <button type="button" className={secondary} onClick={() => setRetry(value => value+1)}>Retry list</button></p>}
    {notice && <p role="status">{notice}</p>}
  </>;
}

function Summary({ review }: { review: Preview }) {
  return <div className="archive-summary">
    <h3>Restore preview</h3>
    <p>{privacy(review.privacy_mode)} · Fresh approvals required</p>
    {review.settings && <p>Preferences · {review.settings.default_agent_type} · {review.settings.default_local_model} · {review.settings.default_online_model}</p>}
    <details>
      <summary>{countLabel(review.chats.length, 'saved chat')}</summary>
      {review.chats.map((chat, index) => <p key={index}>{chatLabel(chat)} · {countLabel(chat.turns, 'turn')}</p>)}
    </details>
    <details>
      <summary>{countLabel(review.skills.length, 'skill')} · Disabled</summary>
      {review.skills.map(skill => <p key={skill.name}>{skill.name} · {countLabel(skill.versions, 'version')}</p>)}
    </details>
    <details>
      <summary>{countLabel(review.routines.length, 'routine')} · Paused for review</summary>
      {review.routines.map((routine, index) => <p key={index}>
        {routine.name}{routine.page && ' · ' + routine.page}
        {routine.skill && ' · ' + review.skills[routine.skill-1].name}
        {routine.predecessor && ' · After ' + review.routines[routine.predecessor-1].name}
      </p>)}
    </details>
    {review.omitted > 0 && <p>{countLabel(review.omitted, 'sensitive message')} replaced.</p>}
    <p>Review trusted files only. Private folders become private chats. Check each imported skill and routine before enabling it. Preview expires after 10 minutes.</p>
  </div>;
}

function Restore() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [name, setName] = useState('');
  const [result, setResult] = useState<Profile | null>(null);
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const select = (selected: File | null) => {
    setPreview(null);
    setFile(null);
    setError('');
    if (!selected) return;
    if (!selected.size || selected.size > limit) {
      setError('Choose a nonempty JSON backup up to 4 MiB.');
      return;
    }
    setFile(selected);
  };
  const inspect = async () => {
    if (!file) return;
    setProgress('Checking the file and its references…');
    setError('');
    setPreview(null);
    try {
      const response = await request('preview', file);
      setPreview(await response.json());
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not preview the backup.');
    } finally {
      setProgress('');
    }
  };
  const restore = async () => {
    if (!file || !preview || !name.trim()) return;
    setProgress('Creating a new profile and restoring selected items…');
    setError('');
    try {
      // Preserve the original bytes for server-side validation and preview binding.
      const payload = new Blob([
        '{"archive":', file, ',"confirmed":true,"receipt":', JSON.stringify(preview.receipt),
        ',"name":', JSON.stringify(name.trim()), '}',
      ], { type: 'application/json' });
      const response = await request('restore', payload);
      setResult(await response.json());
      setFile(null);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Check your profiles before retrying.');
    } finally {
      setPreview(null);
      setProgress('');
    }
  };
  if (result) return <div className="archive-summary">
    <h3 role="status">Restored to {result.name}</h3>
    <p>Reconnect accounts in the new profile. Review imported skills before enabling them, then check paused routines under suggestions and set their access.</p>
    <div className="archive-actions">
      <button type="button" className={primary} onClick={() => switchProfile(result.key)}>Open restored profile</button>
      <button type="button" className={secondary} onClick={() => switchProfile(result.key, '/settings')}>Reconnect accounts</button>
      <button type="button" className={secondary} onClick={() => switchProfile(result.key, '/settings#routines')}>Review routines</button>
    </div>
  </div>;
  return <>
    <p>Preview a local JSON backup before making a new profile. Existing profiles stay untouched.</p>
    <fieldset disabled={!!progress} className="archive-fields">
      <div className="archive-actions">
        <label>Backup file
          <input type="file" accept=".json,application/json" onChange={event => select(event.target.files?.[0] || null)} />
        </label>
        <button type="button" className={secondary} onClick={inspect} disabled={!file}>Preview backup</button>
      </div>
      {preview && <>
        <Summary review={preview} />
        <div className="archive-actions">
          <label>New profile name
            <input type="text" maxLength={64} value={name} onChange={event => setName(event.target.value)} placeholder="Restored agent" />
          </label>
          <button type="button" className={primary} disabled={!name.trim()} onClick={restore}>Restore into new profile</button>
        </div>
      </>}
    </fieldset>
    {progress && <Progress message={progress} />}
    {error && <p role="alert">{error}</p>}
  </>;
}

export default function ArchivePanel() {
  const [restore, setRestore] = useState(false);
  return <section aria-label="Agent backup" className="archive-panel">
    <h2>Back up and restore</h2>
    <p>Keep a copy on this device. Attachments, tool history, credentials, connections, access grants and running processes are excluded.</p>
    <div role="group" aria-label="Backup options" className="archive-actions">
      <button type="button" className={secondary} aria-pressed={!restore} onClick={() => setRestore(false)}>Back up</button>
      <button type="button" className={secondary} aria-pressed={restore} onClick={() => setRestore(true)}>Restore</button>
    </div>
    {restore ? <Restore /> : <Backup />}
  </section>;
}
