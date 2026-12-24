import React, { useEffect, useState } from 'react';

export type Selection = { id: string; weight: number };
type Entry = { id: string; name: string; size: number };
type Library = { entries: Entry[]; defaults: { loras: Selection[] } };

async function readLibrary(res: Response, failure: string): Promise<Library> {
  const data = await res.json().catch(() => null);
  if (!res.ok)
    throw new Error(typeof data?.detail === 'string' && data.detail.trim() ? data.detail : failure);
  if (
    !Array.isArray(data?.entries) ||
    !Array.isArray(data?.defaults?.loras) ||
    !data.entries.every(
      (e: Entry) =>
        typeof e?.id === 'string' && typeof e.name === 'string' && typeof e.size === 'number',
    ) ||
    !data.defaults.loras.every(
      (a: Selection) =>
        typeof a?.id === 'string' && typeof a.weight === 'number' && validStrength(a),
    )
  ) {
    throw new Error('The server returned an unreadable LoRA library. Reopen it to refresh.');
  }
  return data;
}

export type DraftSelection = { id: string; weight: number | string };

export function validStrength({ weight }: DraftSelection) {
  if (typeof weight === 'string' && !/^[+-]?(?:\d+|\d*\.\d+)$/.test(weight)) return false;
  return Number(weight) !== 0 && Math.abs(Number(weight)) <= 2;
}

export function normalizeStack(items: DraftSelection[]): Selection[] {
  return items.map(({ id, weight }) => ({ id, weight: Number(weight) }));
}

type Props = {
  model: string;
  value?: DraftSelection[] | null;
  onStackBlocked?: (blocked: boolean) => void;
  change?: (items: DraftSelection[] | null) => void;
};

export default function VideoLoras(props: Props) {
  const [open, setOpen] = useState(false);
  const [pending, setPending] = useState(false);
  return (
    <div className="video-loras">
      {!props.change && (
        <button
          type="button"
          aria-expanded={open}
          disabled={pending}
          onClick={() => setOpen(!open)}
        >
          Manage video LoRAs
        </button>
      )}
      {(props.change || open) && (
        <LibraryEditor key={props.model} {...props} pending={pending} setPending={setPending} />
      )}
    </div>
  );
}

function LibraryEditor({
  model,
  value,
  change,
  onStackBlocked,
  pending,
  setPending,
}: Props & {
  pending: boolean;
  setPending: (busy: boolean) => void;
}) {
  const [data, setData] = useState<Library>();
  const [draft, setDraft] = useState<DraftSelection[]>();
  const [file, setFile] = useState<File>();
  const [name, setName] = useState('');
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const path = '/api/v1/media/loras/' + model;
  const stack = change
    ? (value ?? data?.defaults.loras ?? [])
    : (draft ?? data?.defaults.loras ?? []);
  const missing = data ? stack.filter((a) => !data.entries.some((entry) => entry.id === a.id)) : [];
  const blocked = missing.length > 0 || (!data && stack.length > 0);
  useEffect(() => {
    onStackBlocked?.(blocked);
  }, [blocked, onStackBlocked]);
  const valid = stack.every(validStrength);
  const update = (items: DraftSelection[]) => {
    setMessage('');
    if (data) setError('');
    if (change) change(items);
    else setDraft(items);
  };
  useEffect(() => {
    let active = true;
    fetch(path)
      .then(async (res) => {
        const library = await readLibrary(res, 'Could not open the local library.');
        if (active) {
          setData(library);
          setError('');
        }
      })
      .catch((e) => {
        if (active) setError(e instanceof Error ? e.message : String(e));
      });
    return () => {
      active = false;
    };
  }, [path]);
  async function manage(method: 'POST' | 'PUT' | 'DELETE', entry?: Entry) {
    if (
      entry &&
      !window.confirm(
        'Remove ' +
          entry.name +
          ' from this library and its defaults? Existing renders and the original file will stay intact.',
      )
    )
      return;
    const init: RequestInit = { method };
    if (method === 'POST' && file) {
      const form = new FormData();
      form.append('name', name.trim());
      form.append('file', file);
      init.body = form;
    }
    if (method === 'PUT') {
      init.headers = { 'Content-Type': 'application/json' };
      init.body = JSON.stringify({ loras: normalizeStack(stack) });
    }
    setPending(true);
    setMessage('');
    setError('');
    try {
      const res = await fetch(path + (entry ? '/' + entry.id : ''), init);
      const result = await readLibrary(
        res,
        'Could not update the local LoRA library. Reopen it to refresh.',
      );
      setData(result);
      if (method === 'PUT') setDraft(undefined);
      if (entry) setDraft((prev) => prev?.filter((a) => a.id !== entry.id));
      if (method === 'POST') {
        setFile(undefined);
        setName('');
      }
      setMessage(
        method === 'PUT'
          ? 'LoRA defaults saved.'
          : entry
            ? 'Removed from library.'
            : 'Imported. Select it below to use it.',
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPending(false);
    }
  }
  return (
    <>
      {error && <p role="alert">{error}</p>}
      {message && <p role="status">{message}</p>}
      {!data && !error && <p>Loading local library…</p>}
      {(change || data) && (
        <fieldset disabled={pending}>
          <legend>
            {change
              ? 'LoRAs · ' +
                (value == null
                  ? 'Saved defaults'
                  : value.length
                    ? value.length + ' selected'
                    : 'Off')
              : 'Default LoRAs for this model'}
          </legend>
          {!change && (
            <>
              <p>
                Choose a downloaded Wan 2.1 1.3B .safetensors file, up to 2 GiB. Geist keeps a local
                copy. Only local chat models can see the library.
              </p>
              <input
                aria-label="Choose LoRA file"
                type="file"
                accept=".safetensors"
                onChange={(e) => {
                  const next = e.target.files?.[0];
                  e.currentTarget.value = '';
                  setError('');
                  setMessage('');
                  setFile(next);
                  setName(
                    next?.name
                      .replace(/\.safetensors$/i, '')
                      .replace(/[^\w .()+-]/g, ' ')
                      .slice(0, 80) ?? '',
                  );
                }}
              />
              {file && (
                <div className="media-actions">
                  <label>
                    Local name
                    <input
                      value={name}
                      maxLength={80}
                      onChange={(e) => {
                        setError('');
                        setName(e.target.value);
                      }}
                    />
                  </label>
                  <button
                    type="button"
                    disabled={!name.trim() || file.size > 2 ** 31}
                    onClick={() => void manage('POST')}
                  >
                    Import LoRA
                  </button>
                  <span>{file.name}</span>
                  {file.size > 2 ** 31 && <p role="alert">File exceeds 2 GiB.</p>}
                </div>
              )}
            </>
          )}
          {change && (
            <div className="media-actions">
              <button type="button" onClick={() => change(null)}>
                Use saved defaults
              </button>
              <button type="button" onClick={() => change([])}>
                Disable LoRAs
              </button>
            </div>
          )}
          {data && !data.entries.length && <p>No LoRAs yet. Add one in Models.</p>}
          {data && data.entries.length > 0 && (
            <p>Choose up to four. Set each strength from −2 to 2. Uncheck to disable.</p>
          )}
          {missing.map(({ id }) => (
            <div className="media-actions lora-entry" key={id}>
              <span role="alert">Missing LoRA · {id.slice(0, 8)}</span>
              <button
                type="button"
                aria-label={'Remove missing LoRA ' + id.slice(0, 8)}
                onClick={() => update(stack.filter((a) => a.id !== id))}
              >
                Remove from selection
              </button>
            </div>
          ))}
          {data?.entries.map((entry) => {
            const selected = stack.find((a) => a.id === entry.id);
            return (
              <div className="media-actions lora-entry" key={entry.id}>
                <label>
                  <input
                    type="checkbox"
                    disabled={!selected && stack.length >= 4}
                    checked={!!selected}
                    onChange={() =>
                      update(
                        selected
                          ? stack.filter((a) => a.id !== entry.id)
                          : [...stack, { id: entry.id, weight: 1 }],
                      )
                    }
                  />{' '}
                  {entry.name}
                </label>
                <small>{entry.id.slice(0, 8)}</small>
                {selected && (
                  <label>
                    Strength
                    <input
                      type="text"
                      inputMode="decimal"
                      aria-invalid={!validStrength(selected)}
                      required
                      aria-label={entry.name + ' strength'}
                      value={selected.weight}
                      onChange={(e) =>
                        update(
                          stack.map((a) =>
                            a.id === selected.id ? { ...a, weight: e.target.value } : a,
                          ),
                        )
                      }
                    />
                  </label>
                )}
                {!change && (
                  <button type="button" onClick={() => void manage('DELETE', entry)}>
                    Remove
                  </button>
                )}
              </div>
            );
          })}
          {!valid && <p role="alert">Choose nonzero strengths between −2 and 2.</p>}
          {!change && (
            <button
              type="button"
              disabled={!draft || !valid || missing.length > 0}
              onClick={() => void manage('PUT')}
            >
              Save LoRA defaults
            </button>
          )}
        </fieldset>
      )}
    </>
  );
}
