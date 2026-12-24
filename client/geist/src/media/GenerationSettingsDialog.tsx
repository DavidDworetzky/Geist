import React, { useEffect, useRef, useState } from 'react';
import '../Media.css';
import VideoLoras, { DraftSelection, normalizeStack, validStrength } from '../VideoLoras';
import { MediaProfile, MediaRecipe } from './types';

export function GenerationSettingsDialog({
  profile,
  initial,
  apply,
  dismiss,
}: {
  profile: MediaProfile;
  initial: MediaRecipe;
  apply: (value: MediaRecipe) => void;
  dismiss: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [form, setForm] = useState(initial);
  const [loras, setLoras] = useState<DraftSelection[] | null | undefined>(initial.loras);
  const [stackBlocked, setStackBlocked] = useState(Boolean(initial.loras?.length));
  const invalidStack = stackBlocked || loras?.some((item) => !validStrength(item));
  const video = profile.kind === 'video';
  const patch = (value: Partial<MediaRecipe>) => setForm((prev) => ({ ...prev, ...value }));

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
