import React, { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import VideoLoras, { DraftSelection, normalizeStack, Selection, validStrength } from './VideoLoras';
import './Media.css';

type Kind = 'image' | 'video';
type Profile = {
  id: string;
  kind: Kind;
  title: string;
  installed: boolean;
  supported: boolean;
  sizes: string[];
  defaults: Omit<Recipe, 'model' | 'prompt'>;
  missing: number;
  bytes: number;
  components: string[];
  installing?: boolean;
  received?: number;
  error?: string;
};
type Recipe = {
  loras?: Selection[] | null;
  model: string;
  prompt: string;
  negative_prompt?: string;
  size: string;
  seconds?: number;
  sampler: string;
  scheduler?: string;
  flow_shift?: number;
  steps: number;
  guidance?: number;
  seed: number | null;
};
type Job = {
  id: string;
  kind: Kind;
  model: string;
  status: string;
  chat_id: number;
  error?: string;
  bytes: number;
  created: string;
  recipe?: Recipe;
  private_loras?: boolean;
  lora_names?: Record<string, string>;
};
const base = '/api/v1/media';
const busy = (j: Job) =>
  ['queued', 'waiting_for_device', 'loading', 'generating', 'encoding'].includes(j.status);
const gb = (n: number) => (n / 1e9).toFixed(2) + ' GB';

class MediaRequestError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const res = await fetch(base + path, {
    method,
    ...(body
      ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
      : {}),
  });
  if (!res.ok) {
    const detail = (await res.json().catch(() => ({}))).detail;
    throw new MediaRequestError(
      typeof detail === 'string' ? detail : 'Check the generation settings and try again.',
      res.status,
    );
  }
  return res.status === 204 ? undefined : res.json();
}

function useMedia<T>(path: string, active: (data: T) => boolean) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState('');
  const [revision, refresh] = React.useReducer((n: number) => n + 1, 0);
  const reload = useCallback(() => refresh(), []);
  useEffect(() => {
    let ignore = false;
    let failures = 0;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const value = await request<T>(path);
        if (ignore) return;
        setError('');
        failures = 0;
        setData(value);
        if (active(value)) timer = setTimeout(poll, document.hidden ? 10000 : 2000);
      } catch (e) {
        if (ignore) return;
        setError(e instanceof Error ? e.message : String(e));
        if (!(e instanceof MediaRequestError) || e.status >= 500 || [408, 429].includes(e.status)) {
          timer = setTimeout(poll, Math.min(30000, 2000 * 2 ** failures++));
        }
      }
    };
    void poll();
    return () => {
      ignore = true;
      clearTimeout(timer);
    };
  }, [path, revision, active]);
  return { data, error, setError, reload };
}

const installing = (profiles: Profile[]) =>
  Array.isArray(profiles) && profiles.some((p) => p.installing);
const hasPending = (rows: Job[]) => Array.isArray(rows) && rows.some(busy);
type Defaults = { image_model?: string | null; video_model?: string | null };

export function OnlineImageSetting({
  current,
  change,
  disabled,
}: {
  current?: string | null;
  change: (value: string | null) => void;
  disabled?: boolean;
}) {
  return (
    <label className="online-image-setting">
      <input
        type="checkbox"
        disabled={disabled}
        checked={current === 'online'}
        onChange={(e) => change(e.target.checked ? 'online' : null)}
      />
      <span>
        Use the online image API for chat tools
        <small>
          Enabling this replaces the local image default and sends image prompts to the provider.
        </small>
      </span>
    </label>
  );
}

export function MediaSettings({
  defaults,
  change,
  filter = 'All',
  disabled,
  refreshKey,
}: {
  defaults?: Defaults;
  filter?: string;
  disabled?: boolean;
  refreshKey?: number;
  change?: (key: string, value: string | null) => void;
}) {
  const { data, error, setError, reload } = useMedia<Profile[]>('/models', installing);
  const [pending, setPending] = useState(false);
  useEffect(() => {
    if (refreshKey) reload();
  }, [refreshKey, reload]);
  async function manage(model: Profile, action: string) {
    if (
      action === 'remove' &&
      !window.confirm(
        'Remove ' + model.title + ' weights from this device? Saved media will remain.',
      )
    )
      return;
    setPending(true);
    try {
      await request('/models/' + model.id + '/' + action, 'POST');
      reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPending(false);
    }
  }
  return (
    <>
      {!data && !error && <p role="status">Checking generation models…</p>}
      {error && (
        <div role="alert">
          {error} <button onClick={reload}>Retry</button>
        </div>
      )}
      {Array.isArray(data) &&
        data.map((m) => (
          <section
            key={m.id}
            className="provider-panel local-model-panel media-panel"
            hidden={filter !== 'All' && filter.toLowerCase() !== m.kind}
            aria-label={m.kind === 'image' ? 'Image models' : 'Video models'}
          >
            <div className="provider-panel-header">
              <div>
                <h3>{m.kind === 'image' ? 'Image models' : 'Video models'}</h3>
                <p>
                  {m.kind === 'image'
                    ? 'Generate images from text'
                    : 'Generate video clips from text'}{' '}
                  on this device. Allow 5 GB extra for processing.
                </p>
              </div>
            </div>
            <div className="media-model">
              <div>
                <strong>{m.title}</strong>
                <p>
                  {m.supported
                    ? m.installed
                      ? 'Installed'
                      : gb(m.missing) + ' to download'
                    : 'Requires NVIDIA on Windows or Linux, or Apple Silicon'}
                </p>
                <details>
                  <summary>Files and sources</summary>
                  <ul>
                    {m.components.map((c) => (
                      <li key={c}>{c}</li>
                    ))}
                  </ul>
                  <a
                    href={
                      m.kind === 'image'
                        ? 'https://huggingface.co/black-forest-labs/FLUX.2-klein-4B'
                        : 'https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B'
                    }
                    target="_blank"
                    rel="noreferrer"
                  >
                    Model license
                  </a>
                </details>
                {m.error && <p role="alert">{m.error}</p>}
                {m.installing && <progress aria-label={m.title} max={m.bytes} value={m.received} />}
              </div>
              {change && (
                <label>
                  Default {m.kind} model
                  <select
                    disabled={disabled}
                    value={defaults?.[m.kind === 'image' ? 'image_model' : 'video_model'] ?? ''}
                    onChange={(e) => change(m.kind + '_model', e.target.value || null)}
                  >
                    <option value="">Off</option>
                    <option disabled={!m.installed} value={m.id}>
                      {m.title} · local
                    </option>
                    {m.kind === 'image' && defaults?.image_model === 'online' && (
                      <option disabled value="online">
                        Online image API · chat tool
                      </option>
                    )}
                  </select>
                </label>
              )}
              <div className="media-actions">
                <button
                  type="button"
                  className="button button-secondary"
                  disabled={pending || !m.supported || (!m.installing && installing(data))}
                  onClick={() => void manage(m, m.installing ? 'cancel' : 'install')}
                >
                  {m.installing ? 'Cancel' : m.installed ? 'Verify and repair' : 'Download'}
                </button>
                {m.installed && !m.installing && (
                  <button
                    type="button"
                    className="button button-secondary"
                    onClick={() => void manage(m, 'remove')}
                  >
                    Remove
                  </button>
                )}
              </div>
              {m.kind === 'video' && <VideoLoras model={m.id} />}
            </div>
          </section>
        ))}
    </>
  );
}

function payload(r: Recipe) {
  const {
    model,
    prompt,
    negative_prompt,
    size,
    seconds,
    steps,
    guidance,
    seed,
    sampler,
    scheduler,
    flow_shift,
  } = r;
  return {
    model,
    prompt,
    negative_prompt,
    size,
    seconds,
    steps,
    guidance,
    seed,
    sampler,
    scheduler,
    flow_shift,
    loras: r.loras,
  };
}

export function MediaComposer({
  kind,
  defaults,
  chatId,
  done,
}: {
  kind: Kind;
  defaults?: Defaults | null;
  chatId: number | null;
  done: (id: number) => void;
}) {
  const { data, error, setError } = useMedia<Profile[]>('/models', installing);
  const profile = Array.isArray(data) ? data.find((p) => p.kind === kind) : undefined;
  const video = kind === 'video';
  const selected = video ? defaults?.video_model : defaults?.image_model;
  const [override, setOverride] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [form, setForm] = useState<Recipe>();
  const key = React.useRef('');
  useEffect(() => {
    if (profile) setForm((prev) => prev ?? { ...profile.defaults, model: profile.id, prompt: '' });
  }, [profile]);
  const patch = (value: Partial<Recipe>) => {
    key.current = '';
    if (form) setForm({ ...form, ...value });
  };
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!profile || !form || submitting) return;
    setSubmitting(true);
    key.current ||= crypto.randomUUID();
    try {
      const job = await request<Job>('/jobs', 'POST', {
        ...payload(form),
        model: profile.id,
        chat_id: chatId,
        request_id: key.current,
      });
      patch({ ...profile.defaults, prompt: '', loras: null });
      setOverride(false);
      done(job.chat_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }
  if (!profile?.installed)
    return (
      <p role="status">
        {error ||
          (profile
            ? 'Install a local ' + kind + ' model to create here.'
            : 'Checking models…')}{' '}
        <Link to="/models">Models</Link>
      </p>
    );
  if (!form) return <p role="status">Loading preset…</p>;
  const enabled = override || selected === profile.id;
  return (
    <>
      <form className="media-form" onSubmit={submit}>
        <div className="media-actions">
          {selected === profile.id ? (
            <strong>{profile.title} · local</strong>
          ) : (
            <label>
              <input
                type="checkbox"
                checked={override}
                onChange={(e) => setOverride(e.target.checked)}
              />{' '}
              Use {profile.title} locally for this request
            </label>
          )}
          <select
            aria-label="Size"
            value={form.size}
            onChange={(e) => patch({ size: e.target.value })}
          >
            {profile.sizes.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
          {video && (
            <select
              aria-label="Seconds"
              value={form.seconds!}
              onChange={(e) => patch({ seconds: +e.target.value })}
            >
              {[1, 3, 5].map((s) => (
                <option key={s} value={s}>
                  {s} {s === 1 ? 'second' : 'seconds'}
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            aria-haspopup="dialog"
            disabled={submitting}
            onClick={() => setAdvanced(true)}
          >
            {video ? 'Advanced & LoRAs' : 'Advanced'}
          </button>
        </div>
        <textarea
          aria-label="Generation prompt"
          placeholder={'Describe your ' + kind + '…'}
          required
          maxLength={4000}
          value={form.prompt}
          onChange={(e) => patch({ prompt: e.target.value })}
        />
        {error && <p role="alert">{error}</p>}
        <button className="button" disabled={!enabled || submitting || !form.prompt.trim()}>
          Generate {kind}
        </button>
      </form>
      {advanced && (
        <GenerationSettings
          profile={profile}
          initial={form}
          apply={patch}
          dismiss={() => setAdvanced(false)}
        />
      )}
    </>
  );
}

function GenerationSettings({
  profile,
  initial,
  apply,
  dismiss,
}: {
  profile: Profile;
  initial: Recipe;
  apply: (value: Recipe) => void;
  dismiss: () => void;
}) {
  const dialog = React.useRef<HTMLDialogElement>(null);
  const [form, setForm] = useState(initial);
  const [loras, setLoras] = useState<DraftSelection[] | null | undefined>(initial.loras);
  const [stackBlocked, setStackBlocked] = useState(Boolean(initial.loras?.length));
  const invalidStack = stackBlocked || loras?.some((item) => !validStrength(item));
  const video = profile.kind === 'video';
  const patch = (value: Partial<Recipe>) => setForm((prev) => ({ ...prev, ...value }));
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);
  const close = () => {
    dialog.current?.close();
    dismiss();
  };
  return (
    <dialog
      className="media-settings-dialog"
      ref={dialog}
      aria-labelledby="generation-title"
      onCancel={dismiss}
    >
      <form
        className="media-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (invalidStack) return;
          apply({ ...form, loras: loras ? normalizeStack(loras) : loras });
          close();
        }}
      >
        <header>
          <h2 id="generation-title">Advanced {profile.kind} settings</h2>
          <p>{profile.title} · This generation only</p>
        </header>
        <div className="media-settings-body">
          <div className="media-advanced-fields">
            <label>
              Sampler
              <select value={form.sampler} onChange={(e) => patch({ sampler: e.target.value })}>
                <option value="euler">Euler</option>
                <option value="dpm++2m">DPM++ 2M</option>
              </select>
            </label>
            <label>
              Steps
              <input
                required
                type="number"
                min={1}
                max={50}
                value={form.steps}
                onChange={(e) => patch({ steps: +e.target.value })}
              />
            </label>
            <label>
              Seed
              <input
                type="number"
                min={0}
                max={2147483647}
                placeholder="Random"
                value={form.seed ?? ''}
                onChange={(e) => patch({ seed: e.target.value === '' ? null : +e.target.value })}
              />
            </label>
            {video && (
              <>
                <label>
                  Guidance
                  <input
                    required
                    type="number"
                    min={1}
                    max={12}
                    step={0.1}
                    value={form.guidance}
                    onChange={(e) => patch({ guidance: +e.target.value })}
                  />
                </label>
                <label>
                  Schedule
                  <select
                    value={form.scheduler}
                    onChange={(e) => patch({ scheduler: e.target.value })}
                  >
                    <option value="simple">Simple</option>
                    <option value="discrete">Discrete</option>
                  </select>
                </label>
                <label>
                  Flow shift
                  <input
                    type="number"
                    required
                    step="0.1"
                    min="1"
                    max="10"
                    value={form.flow_shift}
                    onChange={(e) => patch({ flow_shift: +e.target.value })}
                  />
                </label>
                <label className="media-negative">
                  Negative prompt
                  <textarea
                    maxLength={4000}
                    value={form.negative_prompt}
                    onChange={(e) => patch({ negative_prompt: e.target.value })}
                  />
                </label>
              </>
            )}
          </div>
          {video && (
            <VideoLoras
              model={profile.id}
              value={loras}
              change={setLoras}
              onStackBlocked={setStackBlocked}
            />
          )}
        </div>
        <footer className="media-actions">
          <button
            type="button"
            onClick={() => {
              patch(profile.defaults);
              setLoras(null);
            }}
          >
            Reset preset
          </button>
          <button type="button" onClick={close}>
            Cancel
          </button>
          <button className="button" type="submit" disabled={invalidStack}>
            Apply
          </button>
        </footer>
      </form>
    </dialog>
  );
}

export function MediaCard({
  id,
  gallery = false,
  refresh,
}: {
  id: string;
  gallery?: boolean;
  refresh?: () => void;
}) {
  const { data: job, error, setError, reload } = useMedia<Job>('/jobs/' + id, busy);
  const [next, setNext] = useState('');
  const viewer = React.useRef<HTMLDialogElement>(null);
  const [enlarged, setEnlarged] = useState(false);
  const [pending, setPending] = useState(false);
  if (!job) return <p role="status">{error || 'Loading generation…'}</p>;
  const url = base + '/jobs/' + id + '/file/';
  const video = job.kind === 'video';
  if (!job.recipe) return <p role="alert">{job.error || 'Recipe unavailable'}</p>;
  const recipe = job.recipe;
  const canRepeat = !busy(job) && !job.private_loras;
  async function action(type: string) {
    if (
      type === 'delete' &&
      !window.confirm(
        'Delete this file, its prompt and settings permanently? Exported copies and chat messages will remain.',
      )
    )
      return;
    setPending(true);
    try {
      if (type === 'delete') await request('/jobs/' + id, 'DELETE');
      if (type === 'cancel') {
        await request('/jobs/' + id + '/cancel', 'POST');
        reload();
      }
      if (type === 'repeat' && canRepeat) {
        const created = await request<Job>('/jobs', 'POST', {
          ...payload(recipe),
          ...(video ? { loras: recipe.loras ?? [] } : {}),
          request_id: crypto.randomUUID(),
        });
        setNext(created.id);
      }
      refresh?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPending(false);
    }
  }
  return (
    <article className="media-card">
      <div className="media-actions">
        <strong>{job.model}</strong>
        <span role="status">{job.status.replace(/_/g, ' ')}</span>
        {busy(job) && (
          <button disabled={pending} onClick={() => void action('cancel')}>
            Cancel
          </button>
        )}
      </div>
      {job.error && <p role="alert">{job.error}</p>}
      {job.status === 'succeeded' && (
        <>
          {video ? (
            <video controls preload="none" poster={url + 'jpg'}>
              <source src={url + 'mp4'} type="video/mp4" />
              <source src={url + 'webm'} type="video/webm" />
            </video>
          ) : (
            <>
              <button
                className="media-preview"
                aria-label="View full image"
                onClick={() => {
                  setEnlarged(true);
                  viewer.current?.showModal();
                }}
              >
                <img loading="lazy" src={url + (gallery ? 'jpg' : 'png')} alt={recipe.prompt} />
              </button>
              <dialog ref={viewer} aria-label="Full image" onClose={() => setEnlarged(false)}>
                <button onClick={() => viewer.current?.close()}>Close</button>
                {enlarged && <img src={url + 'png'} alt={recipe.prompt} />}
              </dialog>
            </>
          )}
          <div className="media-actions">
            {(video ? ['mp4', 'webm'] : ['png']).map((ext) => (
              <a key={ext} download href={url + ext + '?download=true'}>
                Download {ext.toUpperCase()}
              </a>
            ))}
            <small>{(job.bytes / 1e6).toFixed(1)} MB</small>
          </div>
        </>
      )}
      <details>
        <summary>Prompt and settings · {recipe.size}</summary>
        <p>{recipe.prompt}</p>
        {video && (
          <p>
            LoRAs ·{' '}
            {job.private_loras
              ? 'Private \u00b7 repeat on the generating device'
              : recipe.loras
                  ?.map((a) => (job.lora_names?.[a.id] ?? a.id.slice(0, 8)) + ' × ' + a.weight)
                  .join(', ') || 'Off'}
          </p>
        )}
        {recipe.negative_prompt && <p>Avoid {recipe.negative_prompt}</p>}
        <p>
          {recipe.steps} steps · seed {recipe.seed} · {recipe.sampler}
          {video
            ? ' · ' +
              recipe.scheduler +
              ' · guidance ' +
              recipe.guidance +
              ' · shift ' +
              recipe.flow_shift +
              ' · ' +
              recipe.seconds +
              's'
            : ''}
        </p>
        {canRepeat && (
          <button disabled={pending} onClick={() => void action('repeat')}>
            {job.status === 'succeeded' ? 'Repeat same seed' : 'Retry'} in a new chat
          </button>
        )}
      </details>
      {error && <p role="alert">{error}</p>}
      {next && <Link to="/media">New generation queued · View gallery</Link>}
      {!gallery && <Link to="/media">Media gallery</Link>}
      {gallery && !busy(job) && (
        <button disabled={pending} onClick={() => void action('delete')}>
          Delete
        </button>
      )}
    </article>
  );
}

export default function MediaGallery() {
  const [kind, setKind] = useState('');
  const [offset, setOffset] = useState(0);
  const { data, error, reload } = useMedia<Job[]>(
    '/jobs?offset=' + offset + (kind ? '&kind=' + kind : ''),
    hasPending,
  );
  return (
    <section className="models-page">
      <div className="page-header">
        <div>
          <p className="section-eyebrow">On this device</p>
          <h2>Media</h2>
          <p>Files and prompts stay here after chat deletion. Delete them here to remove them.</p>
        </div>
        <select
          aria-label="Media type"
          value={kind}
          onChange={(e) => {
            setKind(e.target.value);
            setOffset(0);
          }}
        >
          <option value="">All media</option>
          <option value="image">Images</option>
          <option value="video">Videos</option>
        </select>
      </div>
      {error && <p role="alert">{error}</p>}
      {data?.length === 0 && (
        <p>
          No generations here yet. <Link to="/chat">Create in chat</Link>
        </p>
      )}
      <div className="media-grid">
        {data?.map((j) => (
          <MediaCard key={j.id} id={j.id} gallery refresh={reload} />
        ))}
      </div>
      <div className="media-actions">
        {offset > 0 && <button onClick={() => setOffset(offset - 24)}>Newer</button>}
        {data?.length === 24 && <button onClick={() => setOffset(offset + 24)}>Older</button>}
      </div>
    </section>
  );
}
