import React, { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import '../Media.css';
import { getMediaErrorMessage, mediaJobFileBaseUrl, mediaRequest } from './api';
import { profileUrl } from '../agentProfiles';
import { isMediaJobPending, MediaJob, toRecipePayload } from './types';
import { useMediaQuery } from './useMediaQuery';

export function MediaCard({
  id,
  job: providedJob,
  gallery = false,
  refresh,
}: {
  id: string;
  job?: MediaJob;
  gallery?: boolean;
  refresh?: () => void;
}) {
  const usesProvidedJob = providedJob !== undefined && 'recipe' in providedJob;
  const {
    data: polledJob,
    error: pollError,
    setError: setPollError,
    reload,
  } = useMediaQuery<MediaJob>('/jobs/' + id, isMediaJobPending, !usesProvidedJob);
  const job = usesProvidedJob ? providedJob : polledJob;
  const [actionError, setActionError] = useState('');
  const [next, setNext] = useState('');
  const viewer = useRef<HTMLDialogElement>(null);
  const [enlarged, setEnlarged] = useState(false);
  const [pending, setPending] = useState(false);

  const error = actionError || (usesProvidedJob ? '' : pollError);
  if (!job) return <p role="status">{error || 'Loading generation…'}</p>;
  const fileUrl = (extension: string) => profileUrl(mediaJobFileBaseUrl(id) + extension);
  const video = job.kind === 'video';
  if (!job.recipe) return <p role="alert">{job.error || 'Recipe unavailable'}</p>;
  const recipe = job.recipe;
  const canRepeat = !isMediaJobPending(job) && !job.private_loras;

  async function action(type: string) {
    if (
      type === 'delete' &&
      !window.confirm(
        'Delete this file, its prompt and settings permanently? Exported copies and chat messages will remain.',
      )
    )
      return;
    setPending(true);
    setActionError('');
    if (!usesProvidedJob) setPollError('');
    try {
      if (type === 'delete') await mediaRequest('/jobs/' + id, 'DELETE');
      if (type === 'cancel') {
        await mediaRequest('/jobs/' + id + '/cancel', 'POST');
        if (!usesProvidedJob) reload();
      }
      if (type === 'repeat' && canRepeat) {
        const created = await mediaRequest<MediaJob>('/jobs', 'POST', {
          ...toRecipePayload(recipe),
          ...(video ? { loras: recipe.loras ?? [] } : {}),
          request_id: crypto.randomUUID(),
        });
        setNext(created.id);
      }
      refresh?.();
    } catch (err) {
      setActionError(getMediaErrorMessage(err));
    } finally {
      setPending(false);
    }
  }

  return (
    <article className="media-card">
      <div className="media-actions">
        <strong>{job.model}</strong>
        <span role="status">{job.status.replace(/_/g, ' ')}</span>
        {isMediaJobPending(job) && (
          <button disabled={pending} onClick={() => void action('cancel')}>
            Cancel
          </button>
        )}
      </div>
      {job.error && <p role="alert">{job.error}</p>}
      {job.status === 'succeeded' && (
        <>
          {video ? (
            <video controls preload="none" poster={fileUrl('jpg')}>
              <source src={fileUrl('mp4')} type="video/mp4" />
              <source src={fileUrl('webm')} type="video/webm" />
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
                <img
                  loading="lazy"
                  src={fileUrl(gallery ? 'jpg' : 'png')}
                  alt={recipe.prompt}
                />
              </button>
              <dialog ref={viewer} aria-label="Full image" onClose={() => setEnlarged(false)}>
                <button onClick={() => viewer.current?.close()}>Close</button>
                {enlarged && <img src={fileUrl('png')} alt={recipe.prompt} />}
              </dialog>
            </>
          )}
          <div className="media-actions">
            {(video ? ['mp4', 'webm'] : ['png']).map((ext) => (
              <a key={ext} download href={fileUrl(ext + '?download=true')}>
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
      {gallery && !isMediaJobPending(job) && (
        <button disabled={pending} onClick={() => void action('delete')}>
          Delete
        </button>
      )}
    </article>
  );
}
