import React, { useCallback, useEffect, useRef, useState } from 'react';
import SettingsToggle from './SettingsToggle';

type Action = 'enable' | 'disable' | 'rebuild' | 'download' | 'cancel' | 'remove' | 'clear';
type Confirmation = 'download' | 'remove' | 'clear' | 'rebuild';

interface Status {
  enabled: boolean;
  automatic: boolean;
  runtime_ready: boolean;
  unlocked: boolean;
  model: string;
  size: number;
  downloaded: number;
  status: string;
  phase: string;
  completed: number;
  total: number;
  deferred: number;
}

function indexMessage(state: Status) {
  if (state.phase === 'stopping') return 'Waiting for the current model operation to finish...';
  if (!state.enabled) return 'Off. Existing indexes stay on this device.';
  if (!state.automatic) return 'Manual indexing is active. Rebuild to start automatic updates.';
  switch (state.phase) {
    case 'ready': return 'Up to date. Changes are indexed automatically.';
    case 'partial': return `${state.deferred} chats deferred. Geist will retry automatically.`;
    case 'locked': return 'Indexing paused until storage is unlocked.';
    case 'error': return 'Indexing paused. Check storage and the model. Geist will retry.';
    case 'filtering': return 'Preparing keyword search...';
    case 'indexing': return `Indexing ${state.completed} of ${state.total} chats...`;
    case 'updating': return 'Updating changed conversations...';
    default: return 'Preparing semantic search...';
  }
}

export default function RecallSettingsSection() {
  const [state, setState] = useState<Status>();
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [unavailable, setUnavailable] = useState('');
  const [pollFailures, setPollFailures] = useState(0);
  const [confirmation, setConfirmation] = useState<Confirmation>();
  const request = useRef<AbortController>();

  const refresh = useCallback(async (action?: Action, polling = false) => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    if (action) {
      setBusy(true);
      setNotice('');
      setConfirmation(undefined);
    }
    try {
      const response = await fetch('/api/v1/recall', {
        signal: controller.signal, cache: 'no-store',
        ...(action ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(action === 'download' ? { action, consent: true } : { action }),
        } : {}),
      });
      if (!response.ok) {
        if (controller.signal.aborted) return;
        if (response.status === 403 || (response.status === 409 && !action)) {
          setState(undefined);
          setUnavailable(response.status === 403
            ? 'Only a local operator with settings access can manage semantic recall.'
            : 'Semantic recall requires a local SQLite workspace.');
          return;
        }
        if (polling) throw new Error();
        if (response.status === 409) {
          const body = await response.json();
          if (!controller.signal.aborted) setError(typeof body?.detail === 'string'
            ? body.detail : 'Recall settings changed. Refresh the status and try again.');
        } else {
          setError(response.status === 507
            ? 'Free disk space before downloading the model.'
            : 'Could not access local recall settings. Check this device and retry.');
        }
        return;
      }
      const next: Status = await response.json();
      if (!controller.signal.aborted) {
        setPollFailures(0);
        setState(next);
        if (action === 'clear') setNotice('Semantic index cleared.');
        if (action === 'remove') setNotice('Model files removed.');
        setError('');
      }
    } catch {
      if (controller.signal.aborted) return;
      if (polling) setPollFailures(count => count + 1);
      else setError('Could not reach Geist. Retry when connected.');
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    return () => request.current?.abort();
  }, [refresh]);

  const stopping = state?.phase === 'stopping';
  const downloading = !!state && ['queued', 'downloading', 'cancelling'].includes(state.status);
  useEffect(() => {
    if (!state || busy || error || (!state.enabled && !downloading && !stopping)) return;
    const active = downloading || stopping || ['starting', 'filtering', 'updating', 'indexing'].includes(state.phase);
    const timer = window.setTimeout(() => void refresh(undefined, true), active && !pollFailures ? 1500 : 10000);
    return () => window.clearTimeout(timer);
  }, [state, busy, error, downloading, refresh, pollFailures, stopping]);

  if (unavailable) return <section className="settings-section" aria-label="Conversation recall">
    <header className="settings-section-header">
      <h3>Conversation recall</h3>
      <p>{unavailable}</p>
    </header>
  </section>;

  const installed = state?.status === 'installed';
  const size = Math.ceil((state?.size || 0) / 1000000);
  const prompts = {
    download: `Download ${state?.model} (MIT, ${size} MB) from Hugging Face? This contacts Hugging Face without sending conversations.`,
    remove: 'Remove local encoder files and partial downloads? Chats and indexes stay on this device.',
    clear: 'Clear the encrypted semantic index? Original chats, keyword filters and saved citations stay available.',
    rebuild: 'Rebuild the semantic index from eligible conversations and keep it updated automatically?',
  };

  return <section className="settings-section" aria-label="Conversation recall">
    <header className="settings-section-header">
      <div className="settings-field-header">
        <h3>Conversation recall</h3>
        <span className="settings-value-pill">Experimental</span>
      </div>
      <p>Find related wording in earlier chats. Each search still needs approval to share excerpts with the active model.</p>
    </header>
    {error && <div className="recall-controls" role="alert">
      {error}
      <button type="button" className="button button-small" disabled={busy}
        onClick={() => void refresh()}>Retry</button>
    </div>}
    {!state && !error && <p role="status">Checking this device...</p>}
    {pollFailures > 0 && <p role="status">Status unavailable. Retrying automatically...</p>}
    {notice && <p role="status" className="settings-description">{notice}</p>}
    {state && <>
      <SettingsToggle label="Semantic recall" checked={state.enabled}
        disabled={busy || stopping || !!error || !!confirmation || (!state.enabled && (!installed || !state.unlocked || !state.runtime_ready))}
        description="Automatically build encrypted keyword and semantic indexes on this device. Excludes local-only and memory-disabled chats. Changes apply immediately."
        onChange={on => void refresh(on ? 'enable' : 'disable')} />
      <div className="settings-field">
        <div className="settings-field-header">
          <span className="settings-label">{state.model}</span>
          <span className="settings-description">{installed ? 'Installed' : downloading ? 'Downloading' : 'Not installed'} ({size} MB)</span>
        </div>
        {state.status === 'unavailable'
          ? <p role="alert">Model storage unavailable. Check this device and reopen settings.</p>
          : !state.runtime_ready && <p className="settings-description">This build needs the local-transformers runtime for semantic recall.</p>}
        {!state.unlocked && <p className="settings-description">Unlock encrypted storage to enable indexing.</p>}
        {downloading && <progress className="recall-progress" aria-label="Encoder download" max={state.size} value={state.downloaded} />}
        {state.status === 'failed' && <p role="alert">Download failed. Check your connection and available space.</p>}
        <p className="settings-description" role="status">{indexMessage(state)}</p>
        {state.phase === 'indexing' && state.total > 0 &&
          <progress className="recall-progress" aria-label="Chats indexed" max={state.total} value={state.completed} />}
      </div>
      {stopping ? null : confirmation ? <div className="settings-field">
        <p className="settings-description">{prompts[confirmation]}</p>
        <div className="recall-controls">
          <button className="button button-small" type="button" disabled={busy || !!error}
            onClick={() => void refresh(confirmation)}>Confirm {confirmation}</button>
          <button className="button button-small" type="button" onClick={() => setConfirmation(undefined)}>Cancel</button>
        </div>
      </div> : <div className="recall-controls">
        {downloading && <button className="button button-small" type="button" disabled={busy || state.status === 'cancelling'}
          onClick={() => void refresh('cancel')}>Cancel download</button>}
        {!state.enabled && !installed && !downloading &&
          <button className="button button-small" type="button" disabled={busy || !state.runtime_ready}
            onClick={() => setConfirmation('download')}>Download model</button>}
        {!state.enabled && !downloading && ['installed', 'failed', 'cancelled'].includes(state.status) &&
          <button className="button button-small" type="button" disabled={busy}
            onClick={() => setConfirmation('remove')}>Remove model</button>}
        {!state.enabled && <button className="button button-small" type="button" disabled={busy}
          onClick={() => setConfirmation('clear')}>Clear semantic index</button>}
        {state.enabled && <button className="button button-small" type="button"
          disabled={busy || !installed || !state.unlocked || !state.runtime_ready}
          onClick={() => setConfirmation('rebuild')}>Rebuild index</button>}
      </div>}
    </>}
  </section>;
}
