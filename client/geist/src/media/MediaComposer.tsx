import React, { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import '../Media.css';
import { getMediaErrorMessage, mediaRequest } from './api';
import { GenerationSettingsDialog } from './GenerationSettingsDialog';
import {
  isAnyModelInstalling,
  MediaDefaults,
  MediaJob,
  MediaKind,
  MediaProfile,
  MediaRecipe,
  toRecipePayload,
} from './types';
import { useMediaQuery } from './useMediaQuery';

export function MediaComposer({
  kind,
  defaults,
  chatId,
  done,
}: {
  kind: MediaKind;
  defaults?: MediaDefaults | null;
  chatId: number | null;
  done: (id: number) => void;
}) {
  const { data, error, setError } = useMediaQuery<MediaProfile[]>('/models', isAnyModelInstalling);
  const profile = Array.isArray(data) ? data.find((p) => p.kind === kind) : undefined;
  const video = kind === 'video';
  const selected = video ? defaults?.video_model : defaults?.image_model;
  const [override, setOverride] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [form, setForm] = useState<MediaRecipe>();
  const requestId = useRef('');

  useEffect(() => {
    if (profile) setForm((prev) => prev ?? { ...profile.defaults, model: profile.id, prompt: '' });
  }, [profile]);

  const patch = (value: Partial<MediaRecipe>) => {
    requestId.current = '';
    if (form) setForm({ ...form, ...value });
  };

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!profile || !form || submitting) return;
    setSubmitting(true);
    requestId.current ||= crypto.randomUUID();
    try {
      const job = await mediaRequest<MediaJob>('/jobs', 'POST', {
        ...toRecipePayload(form),
        model: profile.id,
        chat_id: chatId,
        request_id: requestId.current,
      });
      patch({ ...profile.defaults, prompt: '', loras: null });
      setOverride(false);
      done(job.chat_id);
    } catch (err) {
      setError(getMediaErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  }

  if (!profile?.installed)
    return (
      <p role="status">
        {error ||
          (profile ? 'Install a local ' + kind + ' model to create here.' : 'Checking models…')}{' '}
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
            {profile.sizes.map((size) => (
              <option key={size}>{size}</option>
            ))}
          </select>
          {video && (
            <select
              aria-label="Seconds"
              value={form.seconds!}
              onChange={(e) => patch({ seconds: +e.target.value })}
            >
              {[1, 3, 5].map((seconds) => (
                <option key={seconds} value={seconds}>
                  {seconds} {seconds === 1 ? 'second' : 'seconds'}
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
        <GenerationSettingsDialog
          profile={profile}
          initial={form}
          apply={patch}
          dismiss={() => setAdvanced(false)}
        />
      )}
    </>
  );
}
