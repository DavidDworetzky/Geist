import React, { useEffect, useRef, useState } from 'react';
import './RoutineSources.css';

interface SourceRoutine {
  routine_id: number;
  name: string;
  predecessor_routine_id?: number | null;
  page_url?: string | null;
}

interface SourceProps {
  routineId: number | null;
  routines: SourceRoutine[];
  monitorUrl: string;
  predecessorRoutineId: number | null;
  pageApproved: boolean;
  predecessorApproved: boolean;
  onMonitorUrlChange: (url: string) => void;
  onPredecessorChange: (id: number | null) => void;
  onPageApprovedChange: (approved: boolean) => void;
  onPredecessorApprovedChange: (approved: boolean) => void;
}

interface Page {
  source_url: string;
  retrieved_at: string;
  byte_count: number;
  text: string;
}

interface Version extends Page {
  run_id: number;
  is_baseline: boolean;
  is_refresh?: boolean;
  summary: string | null;
  chat_id: number | null;
}

const endpoint = '/api/v1/public-pages';

async function readResponse<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null);
  if (!response.ok || !payload) {
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : 'Page unavailable.');
  }
  return payload as T;
}

function PageCitation({ page }: { page: Page }) {
  return (
    <div className="routine-page-citation settings-description">
      <bdi>{page.source_url}</bdi>
      <span>
        <time dateTime={page.retrieved_at}>{new Date(page.retrieved_at).toLocaleString()}</time>
        {' · '}{page.byte_count.toLocaleString()} bytes
      </span>
    </div>
  );
}

function PagePreview({ url }: { url: string }) {
  const request = useRef<AbortController | null>(null);
  const [loading, setLoading] = useState(false);
  const [page, setPage] = useState<Page | null>(null);
  const [error, setError] = useState('');

  useEffect(() => () => request.current?.abort(), []);

  const preview = async () => {
    const controller = new AbortController();
    request.current?.abort();
    request.current = controller;
    setLoading(true);
    setPage(null);
    setError('');
    try {
      const response = await fetch(endpoint + '/read', {
        method: 'POST',
        signal: controller.signal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, approved: true }),
      });
      const result = await readResponse<Page>(response);
      if (!controller.signal.aborted) setPage(result);
    } catch (reason) {
      if (!controller.signal.aborted) {
        setError(reason instanceof Error ? reason.message : 'Could not read the page.');
      }
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  };

  return (
    <div className="routine-page-preview">
      <div className="routine-source-row">
        <button type="button" className="button button-secondary button-small" onClick={preview} disabled={loading}>
          {loading ? 'Reading…' : 'Read page once'}
        </button>
        <span className="settings-description">A preview leaves saved history unchanged.</span>
      </div>
      {error && <div role="alert" className="notice notice-error">{error}</div>}
      {page && (
        <div className="routine-page-result">
          <strong>Page preview</strong>
          <PageCitation page={page} />
          <pre className="routine-page-text" dir="auto" tabIndex={0}>{page.text}</pre>
        </div>
      )}
    </div>
  );
}

function predecessors(routines: SourceRoutine[], editingId: number | null) {
  const edges = new Map(routines.map((routine) => [routine.routine_id, routine.predecessor_routine_id]));
  return routines.filter((routine) => {
    let next: number | null | undefined = routine.routine_id;
    const seen = new Set<number>();
    while (next != null) {
      if (next === editingId || seen.has(next)) return false;
      seen.add(next);
      next = edges.get(next);
    }
    return true;
  });
}

export function RoutineSources({
  routineId, routines, monitorUrl, predecessorRoutineId, pageApproved, predecessorApproved,
  onMonitorUrlChange, onPredecessorChange, onPageApprovedChange, onPredecessorApprovedChange,
}: SourceProps) {
  const url = monitorUrl.trim();
  const savedUrl = routines.find((entry) => entry.routine_id === routineId)?.page_url;
  const choices = predecessors(routines, routineId);
  const selected = choices.find((entry) => entry.routine_id === predecessorRoutineId);

  return (
    <fieldset className="routine-sources">
      <legend className="settings-label">Optional inputs</legend>
      <div className="settings-field">
        <label className="settings-label" htmlFor="routine-page-url">Public page to monitor</label>
        <input
          className="form-control"
          id="routine-page-url"
          type="url"
          maxLength={2048}
          autoComplete="off"
          spellCheck={false}
          aria-describedby="routine-page-info"
          placeholder="https://example.org/releases"
          value={monitorUrl}
          onChange={(event) => {
            onMonitorUrlChange(event.target.value);
            onPageApprovedChange(false);
          }}
        />
        <span className="settings-description" id="routine-page-info">
          Use a public HTTP or HTTPS link without private details. Local-Only mode blocks page reads.
        </span>
        {url && <PagePreview key={JSON.stringify([routineId, url])} url={url} />}
        {savedUrl && savedUrl !== url && (
          <span className="settings-description" role="status">
            Saving a different URL or removing this page clears its saved versions.
          </span>
        )}
        {url && (
          <>
            <label className="routine-source-approval">
              <input
                type="checkbox"
                checked={pageApproved}
                onChange={(event) => onPageApprovedChange(event.target.checked)}
              />
              Allow this routine to check this page on every run
            </label>
            <span className="settings-description">
              The first check saves a baseline. Scheduled checks send page excerpts to the selected
              model only on a change. After changing the model or linked routine, choose Run Now
              to generate a fresh summary from the current page.
            </span>
          </>
        )}
      </div>
      <div className="settings-field">
        <label className="settings-label" htmlFor="routine-predecessor">Result from another routine</label>
        <select
          id="routine-predecessor"
          className="form-control"
          value={predecessorRoutineId ?? ''}
          onChange={(event) => {
            onPredecessorChange(event.target.value ? Number(event.target.value) : null);
            onPredecessorApprovedChange(false);
          }}
        >
          <option value="">No other routine</option>
          {predecessorRoutineId != null && !selected && (
            <option value={predecessorRoutineId} disabled>Unavailable routine</option>
          )}
          {choices.map((entry) => (
            <option key={entry.routine_id} value={entry.routine_id}>
              {entry.name} (#{entry.routine_id})
            </option>
          ))}
        </select>
        {selected && (
          <>
            <label className="routine-source-approval">
              <input
                type="checkbox"
                checked={predecessorApproved}
                onChange={(event) => onPredecessorApprovedChange(event.target.checked)}
              />
              Share the last successful result from “{selected.name}” with this routine’s model
            </label>
            <span className="settings-description">
              This routine runs on its own schedule. It needs a saved result from the selected routine.
            </span>
          </>
        )}
      </div>
      {(url || predecessorRoutineId != null) && (
        <span className="settings-description">Tools are disabled for routines using these inputs.</span>
      )}
    </fieldset>
  );
}

interface HistoryProps {
  routineId: number;
  pageUrl: string;
  lastRunAt: string | null;
  lastStatus?: string | null;
}

export function PageHistory({ routineId, pageUrl, lastRunAt, lastStatus }: HistoryProps) {
  return (
    <Versions
      key={JSON.stringify([routineId, pageUrl, lastRunAt, lastStatus])}
      routineId={routineId}
    />
  );
}

const pageSize = 5;

function Versions({ routineId }: { routineId: number }) {
  const [before, setBefore] = useState<number | null>(null);
  const [revision, setRevision] = useState(0);
  const [entries, setEntries] = useState<Version[] | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    setEntries(null);
    setError('');
    const params = new URLSearchParams({ limit: String(pageSize + 1) });
    if (before != null) params.set('before', String(before));
    fetch(endpoint + '/' + routineId + '/history?' + params.toString(), {
      signal: controller.signal,
      cache: 'no-store',
    })
      .then((response) => readResponse<Version[]>(response))
      .then((items) => {
        if (!controller.signal.aborted) setEntries(items);
      })
      .catch(() => {
        if (!controller.signal.aborted) setError('Could not load page history.');
      });
    return () => controller.abort();
  }, [routineId, before, revision]);

  return (
    <section className="routine-page-history" aria-label="Page changes">
      <div className="routine-source-row">
        <strong>Page changes</strong>
        <button
          type="button"
          className="button button-secondary button-small"
          onClick={() => {
            setBefore(null);
            setRevision((value) => value + 1);
          }}
        >
          {before == null ? 'Refresh changes' : 'Latest versions'}
        </button>
      </div>
      {error && <div role="alert">{error}</div>}
      {!entries && !error && <span role="status">Loading page history…</span>}
      {entries?.length === 0 && (
        <span className="settings-description">The first successful check will save a baseline.</span>
      )}
      {entries?.slice(0, pageSize).map((entry) => (
        <article key={entry.run_id} className="routine-page-result">
          <strong>{entry.is_baseline ? 'Baseline saved'
            : entry.is_refresh ? 'Page summary refreshed' : 'Change summarized'}</strong>
          <PageCitation page={entry} />
          {entry.summary && <p dir="auto">{entry.summary}</p>}
          {!entry.is_baseline && !entry.summary && (
            <span className="settings-description">The saved summary is unavailable.</span>
          )}
          {entry.chat_id != null && <a href={'/chat/' + entry.chat_id}>Open summary chat</a>}
          <details>
            <summary>View saved text</summary>
            <pre className="routine-page-text" dir="auto" tabIndex={0}>{entry.text}</pre>
          </details>
        </article>
      ))}
      {entries && entries.length > pageSize && (
        <button
          type="button"
          className="button button-secondary button-small"
          onClick={() => setBefore(entries[pageSize - 1].run_id)}
        >
          Earlier versions
        </button>
      )}
    </section>
  );
}
