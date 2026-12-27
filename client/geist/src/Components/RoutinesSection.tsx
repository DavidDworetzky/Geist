import { useCallback, useEffect, useRef, useState } from 'react';
import { currentProfile, personalKey } from '../agentProfiles';

import RoutineEditor from './RoutineEditor';
import { PageHistory } from './RoutineSources';
import SettingsToggle from './SettingsToggle';
import SkillPicker from './SkillPicker';
import {
  formatTimestamp, normalNextRun, requestRoutine, Routine, RoutineRun, SchedulerHealth,
} from './routineApi';
import './RoutinesSection.css';

export type { Routine, RoutineRun } from './routineApi';

const secondary = 'button button-secondary button-small';

function SchedulerControls({ refresh }: { refresh: number }) {
  const [status, setStatus] = useState<SchedulerHealth | null>(null);
  const [failed, setFailed] = useState(false);
  const [busy, setBusy] = useState(false);
  const sequence = useRef(0);

  const load = useCallback(async (action = 'health') => {
    const current = ++sequence.current;
    if (action !== 'health') setBusy(true);
    try {
      const data = await requestRoutine<SchedulerHealth>(
        'scheduler/' + action, action === 'health' ? 'GET' : 'POST'
      );
      if (current === sequence.current) {
        setStatus(data);
        setFailed(false);
      }
    } catch {
      if (current === sequence.current) setFailed(true);
    } finally {
      if (current === sequence.current) setBusy(false);
    }
  }, []);

  useEffect(() => {
    if (refresh > 0) void load();
  }, [refresh, load]);
  if (failed) return (
    <div className="routine-bar">
      <span className="settings-description">Scheduler status unavailable.</span>
      <button type="button" className={secondary} onClick={() => load()}>Refresh status</button>
    </div>
  );
  if (!status) return null;
  const state = !status.enabled ? 'Disabled on server' : status.blocked ? 'Waiting for worker'
    : status.draining ? 'Draining' : status.paused ? 'Paused' : status.healthy ? 'Running' : 'Unavailable';

  return (
    <div className="routine-bar">
      <div className="settings-field">
        <strong className="settings-label" role="status">Scheduler · {state}</strong>
        {status.active_run_id != null && <span className="settings-description">
          Active run #{status.active_run_id}
        </span>}
        {status.next_due_at && <span className="settings-description">
          Next due {formatTimestamp(status.next_due_at)}
        </span>}
        <span className="settings-description">
          {currentProfile() === personalKey ? 'Pause and resume affect all local agents.' :
            'Manage the shared scheduler from Personal. You can pause individual routines here.'}
        </span>
        {status.paused && <span className="settings-description">New runs wait until you resume.</span>}
      </div>
      {status.enabled && status.running && (
        <div className="settings-inline-actions">
          {currentProfile() === personalKey && <button className={secondary} type="button" disabled={busy || status.draining}
            onClick={() => load(status.paused ? 'resume' : 'pause')}>
            {status.paused ? 'Resume scheduler' : 'Pause scheduler'}
          </button>}
          {status.active_run_id != null && (
            <button type="button" className="button button-danger button-small"
              disabled={busy || status.blocked}
              onClick={() => load('cancel?run_id=' + status.active_run_id)}>
              Cancel active run
            </button>
          )}
        </div>
      )}
    </div>
  );
}

function ScheduleSummary({ routine }: { routine: Routine }) {
  const runtime = [routine.agent_type, routine.model].filter(Boolean).join(' · ');
  return (
    <>
      <div className="routine-row">
        <strong>{routine.name}</strong>
        <span className="settings-description">
          {routine.run_at ? 'Once · ' + formatTimestamp(routine.run_at)
            : routine.cron_expression ? <><code>{routine.cron_expression}</code> ({routine.timezone || 'UTC'})</>
              : 'every ' + routine.interval_minutes + ' min'}
        </span>
        {runtime && <span className="settings-description">{runtime}</span>}
      </div>
      <p className="settings-description routine-prompt" dir="auto">{routine.prompt}</p>
    </>
  );
}

function Suggestion({ routine, routines, onChange }: {
  routine: Routine;
  routines: Routine[];
  onChange: () => void;
}) {
  const [page, setPage] = useState(false);
  const [predecessor, setPredecessor] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const source = routines.find(item => item.routine_id === routine.predecessor_routine_id);
  const expired = Boolean(routine.run_at && new Date(routine.run_at).getTime() <= Date.now());
  const ready = (!routine.page_url || page) && (!routine.predecessor_routine_id || (predecessor && source));

  async function decide(action: 'accept' | 'dismiss') {
    setBusy(true);
    setError('');
    try {
      await requestRoutine('suggestions/' + routine.routine_id + '/' + action, 'POST',
        action === 'accept' ? { page_approved: page, predecessor_approved: predecessor } : undefined);
      onChange();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not review this suggestion.');
      setBusy(false);
    }
  }

  return (
    <article className="routine-card">
      <ScheduleSummary routine={routine} />
      <p className="settings-description">
        {routine.repeat_count ? routine.repeat_count + (routine.repeat_count === 1 ? ' scheduled run' : ' scheduled runs') : 'Repeats indefinitely'}
        {' · '}{routine.missed_policy === 'skip' ? 'Skip if over two minutes late' : 'Catch up once'}
        {!routine.model && !routine.agent_type && ' · Workspace model'}
      </p>
      <p className="settings-description">
        Up to {routine.max_turns} model turns, {routine.max_tool_calls} tool calls and {routine.timeout_seconds} s.
        {' '}{routine.predecessor_routine_id || routine.page_url ? 'Tools disabled for external inputs.'
          : routine.allowed_tools == null ? 'Workspace tool permissions apply.'
            : routine.allowed_tools.length ? 'Selected tools · ' + routine.allowed_tools.join(', ') : 'No tools.'}
      </p>
      {routine.access && <p className="settings-description">
        {routine.access.profile === 'read_only' && 'Read-only tools. '}
        {routine.access.accounts != null && (routine.access.accounts.length
          ? 'Selected connections · ' + routine.access.accounts.map(item => '#' + item.id).join(', ') + '. '
          : 'All connections blocked. ')}
        {routine.access.recipients != null && (routine.access.recipients.length
          ? 'Allowed recipients · ' + routine.access.recipients.join(', ')
          : 'External writes blocked.')}
      </p>}
      {routine.skill_id && routine.skill_revision && (
        <SkillPicker disabled value={{ skill_id: routine.skill_id, revision: routine.skill_revision }}
          onChange={() => {}} />
      )}
      {routine.page_url && <label className="routine-source-approval">
        <input type="checkbox" checked={page} onChange={event => setPage(event.target.checked)} />
        Allow scheduled checks of {routine.page_url} and send changes to this model
      </label>}
      {routine.predecessor_routine_id && <label className="routine-source-approval">
        <input type="checkbox" checked={predecessor} disabled={!source}
          onChange={event => setPredecessor(event.target.checked)} />
        Share the latest successful result from {source?.name ?? 'an unavailable routine'} with this model
      </label>}
      {expired && <span className="settings-description">This one-time suggestion has expired.</span>}
      {error && <div className="notice notice-error" role="alert">{error}</div>}
      <div className="routine-row">
        <button type="button" className="button button-small" disabled={!ready || busy || expired}
          onClick={() => decide('accept')}>Accept schedule</button>
        <button type="button" className={secondary} disabled={busy}
          onClick={() => decide('dismiss')}>Dismiss</button>
      </div>
    </article>
  );
}

function History({ routine }: { routine: Routine }) {
  const [runs, setRuns] = useState<RoutineRun[] | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const request = new AbortController();
    const { signal } = request;
    setError('');
    requestRoutine<RoutineRun[]>(routine.routine_id + '/runs?limit=10', 'GET', undefined, signal)
      .then(data => { if (!signal.aborted) setRuns(data); })
      .catch(() => { if (!signal.aborted) setError('Could not load run history.'); });
    return () => request.abort();
  }, [routine.routine_id, routine.last_run_at, routine.last_status]);

  return (
    <div className="routine-history" data-testid={'routine-history-' + routine.routine_id}>
      {routine.page_url && <PageHistory routineId={routine.routine_id} pageUrl={routine.page_url}
        lastRunAt={routine.last_run_at} lastStatus={routine.last_status} />}
      {error && <div role="alert">{error}</div>}
      {!runs && !error && <p className="settings-description">Loading history...</p>}
      {runs?.length === 0 && <p className="settings-description">No runs yet.</p>}
      {runs?.map(run => (
        <article key={run.run_id} className="settings-description">
          <strong>{run.status}</strong> ({run.trigger_type}) · {formatTimestamp(run.scheduled_for)}
          {run.chat_id !== null && <> · <a href={'/chat/' + run.chat_id}>Open chat</a></>}
          {run.skill_id && <div>Skill {run.skill_id} · v{run.skill_revision}</div>}
          {run.missed_from && <div>
            Missed {formatTimestamp(run.missed_from)}
            {run.missed_through && run.missed_through !== run.missed_from
              ? ' through ' + formatTimestamp(run.missed_through) : ''}
          </div>}
          {run.error && <div>{run.error}</div>}
        </article>
      ))}
    </div>
  );
}

function RoutineCard({ routine, onEdit, onChange }: {
  routine: Routine;
  onEdit: () => void;
  onChange: (deleted: boolean) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const next = normalNextRun(routine);
  const done = Boolean(routine.repeat_count && (routine.scheduled_count || 0) >= routine.repeat_count)
    || Boolean(!routine.enabled && routine.run_at && new Date(routine.run_at).getTime() <= Date.now());

  async function update(method: 'PUT' | 'DELETE' | 'POST', enabled?: boolean) {
    if (method === 'DELETE' && !window.confirm('Delete routine "' + routine.name + '" and its run history?')) return;
    try {
      setError('');
      setBusy(true);
      await requestRoutine(String(routine.routine_id) + (method === 'POST' ? '/run_now' : ''),
        method, method === 'PUT' ? { enabled } : undefined);
      onChange(method === 'DELETE');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not update routine.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <article className="routine-card" data-testid={'routine-' + routine.routine_id}>
      <ScheduleSummary routine={routine} />
      {routine.skill_id && <span className="settings-description">Skill pinned to v{routine.skill_revision}</span>}
      {routine.page_url && <span className="settings-description">Monitoring {routine.page_url}</span>}
      {routine.predecessor_routine_id && <span className="settings-description">
        Uses the last successful result from routine #{routine.predecessor_routine_id}
      </span>}
      {(done || routine.repeat_count != null) && <span className="settings-description">
        {done ? 'Schedule ended · ' : ''}{routine.scheduled_count ?? 0} of {routine.repeat_count} scheduled runs claimed
      </span>}
      {next && <p className="settings-description">Next run: {formatTimestamp(next)}</p>}
      {routine.run_once_requested && (
        <p className="settings-description">Queued for the next scheduler check.</p>
      )}
      {routine.last_status && <p className="settings-description">Last run: {routine.last_status}</p>}
      {routine.last_error && <p className="settings-description">{routine.last_error}</p>}
      {error && <div role="alert" className="notice notice-error">{error}</div>}
      <div className="routine-row">
        <SettingsToggle label="Enabled" checked={routine.enabled} disabled={done || busy}
          onChange={enabled => update('PUT', enabled)} />
        <button type="button" className={secondary} onClick={() => update('POST')}
          disabled={busy || routine.run_once_requested}>Run Now</button>
        <button type="button" className={secondary} onClick={onEdit}>Edit</button>
        <button type="button" className={secondary} aria-expanded={expanded}
          onClick={() => setExpanded(current => !current)}>
          {expanded ? 'Hide History' : 'History'}
        </button>
        <button type="button" className="button button-danger button-small"
          disabled={busy} onClick={() => update('DELETE')}>Delete</button>
      </div>
      {expanded && <History routine={routine} />}
    </article>
  );
}

export default function RoutinesSection() {
  const [routines, setRoutines] = useState<Routine[]>([]);
  const [suggestions, setSuggestions] = useState<Routine[]>([]);
  const [editing, setEditing] = useState<Routine | null>(null);
  const [editorVersion, setEditorVersion] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [refresh, setRefresh] = useState(0);
  const refreshing = useRef(false);
  const refreshPending = useRef(false);

  const fetchRoutines = useCallback(async () => {
    if (refreshing.current) {
      refreshPending.current = true;
      return;
    }
    refreshing.current = true;
    try {
      do {
        refreshPending.current = false;
        const [items, proposals] = await Promise.allSettled([
          requestRoutine<Routine[]>(''), requestRoutine<Routine[]>('suggestions'),
        ]);
        if (items.status === 'fulfilled') setRoutines(items.value);
        if (proposals.status === 'fulfilled') {
          setSuggestions(proposals.value.filter(item => item.approval_status === 'pending'));
        }
        setError(items.status === 'rejected' ? 'Could not load routines.'
          : proposals.status === 'rejected' ? 'Could not refresh suggested routines.' : '');
      } while (refreshPending.current);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load routines.');
    } finally {
      refreshing.current = false;
      setLoading(false);
      setRefresh(previous => previous + 1);
      if (refreshPending.current) void fetchRoutines();
    }
  }, []);

  useEffect(() => {
    void fetchRoutines();
    const timer = window.setInterval(() => {
      if (!document.hidden) void fetchRoutines();
    }, 15000);
    return () => window.clearInterval(timer);
  }, [fetchRoutines]);

  function resetEditor() {
    setEditing(null);
    setEditorVersion(version => version + 1);
  }

  return (
    <section className="settings-section routine-section">
      <header className="settings-section-header">
        <div className="settings-subsection-header">
          <h3>Scheduled Routines</h3>
          <a className="settings-description" href="/activity">Open results</a>
        </div>
        <p>Run a prompt or a saved skill when this server is available. Tools that require your
          approval are denied. Run Now tests a routine without using a scheduled run.</p>
      </header>
      {error && <div role="alert" className="notice notice-error">
        {error}{' '}<button type="button" className={secondary} onClick={fetchRoutines}>Retry</button>
      </div>}
      {routines.some(item => item.scheduler_blocked) && (
        <div role="alert">The scheduler is waiting for a stopped worker to exit. Further routines are paused.</div>
      )}
      <SchedulerControls refresh={refresh} />
      {suggestions.length > 0 && (
        <div className="settings-subsection">
          <span className="settings-label">Suggested routines</span>
          <p className="settings-description">Review the instructions and permissions. Nothing runs until you accept.</p>
          {suggestions.map(item => (
            <Suggestion key={item.routine_id} routine={item} routines={routines} onChange={() => {
              setSuggestions(items => items.filter(entry => entry.routine_id !== item.routine_id));
              void fetchRoutines();
            }} />
          ))}
        </div>
      )}
      <RoutineEditor key={editing?.routine_id ?? 'new-' + editorVersion} original={editing}
        routines={routines} onCancel={resetEditor} onSaved={() => {
          resetEditor();
          void fetchRoutines();
        }} />
      <div className="settings-subsection">
        <span className="settings-label">Your Routines</span>
        {loading ? <div className="empty-state compact">Loading routines...</div>
          : routines.length === 0 ? <div className="empty-state compact">No routines yet.</div>
            : routines.map(item => (
              <RoutineCard key={item.routine_id} routine={item} onEdit={() => setEditing(item)}
                onChange={deleted => {
                  if (deleted && editing?.routine_id === item.routine_id) resetEditor();
                  void fetchRoutines();
                }} />
            ))}
      </div>
    </section>
  );
}
