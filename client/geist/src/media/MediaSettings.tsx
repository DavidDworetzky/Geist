import React, { useState } from 'react';
import '../Media.css';
import { getMediaErrorMessage, mediaRequest } from './api';
import {
  formatGigabytes,
  isAnyModelInstalling,
  MediaDefaults,
  MediaProfile,
} from './types';
import { useMediaQuery } from './useMediaQuery';

export function MediaSettings({
  defaults,
  change,
}: {
  defaults?: MediaDefaults;
  change?: (key: string, value: string | null) => void;
}) {
  const { data, error, setError, reload } = useMediaQuery<MediaProfile[]>(
    '/models',
    isAnyModelInstalling,
  );
  const [pending, setPending] = useState(false);

  async function manage(model: MediaProfile, action: string) {
    if (
      action === 'remove' &&
      !window.confirm(
        'Remove ' + model.title + ' weights from this device? Saved media will remain.',
      )
    )
      return;
    setPending(true);
    try {
      await mediaRequest('/models/' + model.id + '/' + action, 'POST');
      reload();
    } catch (err) {
      setError(getMediaErrorMessage(err));
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="media-panel">
      <h3>Image and video models</h3>
      <p>
        Install once for offline generation. Allow another 5 GB for processing. Saved files and
        prompts stay on this device.
      </p>
      {error && (
        <div role="alert">
          {error} <button onClick={reload}>Retry</button>
        </div>
      )}
      {Array.isArray(data) &&
        data.map((model) => (
          <div key={model.id} className="media-model">
            <div>
              <strong>{model.title}</strong> · {model.kind === 'image' ? 'Image' : 'Video'}
              <p>
                {model.supported
                  ? model.installed
                    ? 'Installed'
                    : formatGigabytes(model.missing) + ' to download'
                  : 'Requires NVIDIA on Windows or Linux, or Apple Silicon'}
              </p>
              <details>
                <summary>Files and sources</summary>
                <ul>
                  {model.components.map((component) => (
                    <li key={component}>{component}</li>
                  ))}
                </ul>
                <a
                  href={
                    model.kind === 'image'
                      ? 'https://huggingface.co/black-forest-labs/FLUX.2-klein-4B'
                      : 'https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B'
                  }
                  target="_blank"
                  rel="noreferrer"
                >
                  Model license
                </a>
              </details>
              {model.error && <p role="alert">{model.error}</p>}
              {model.installing && (
                <progress aria-label={model.title} max={model.bytes} value={model.received} />
              )}
            </div>
            {change && (
              <label>
                Default {model.kind} model
                <select
                  value={defaults?.[model.kind === 'image' ? 'image_model' : 'video_model'] ?? ''}
                  onChange={(e) => change(model.kind + '_model', e.target.value || null)}
                >
                  <option value="">Off</option>
                  <option disabled={!model.installed} value={model.id}>
                    {model.title} · local
                  </option>
                  {model.kind === 'image' && (
                    <option value="online">Online image API · chat tool</option>
                  )}
                </select>
              </label>
            )}
            <div className="media-actions">
              <button
                type="button"
                className="button button-secondary"
                disabled={pending || !model.supported || (!model.installing && isAnyModelInstalling(data))}
                onClick={() => void manage(model, model.installing ? 'cancel' : 'install')}
              >
                {model.installing ? 'Cancel' : model.installed ? 'Verify and repair' : 'Download'}
              </button>
              {model.installed && !model.installing && (
                <button
                  type="button"
                  className="button button-secondary"
                  onClick={() => void manage(model, 'remove')}
                >
                  Remove
                </button>
              )}
            </div>
          </div>
        ))}
    </section>
  );
}
