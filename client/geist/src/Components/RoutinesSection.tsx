import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import SettingsToggle from './SettingsToggle';

export interface Routine {
  routine_id: number;
  name: string;
  prompt: string;
  interval_minutes: number;
  cron_expression?: string | null;
  timezone?: string;
  agent_type?: 'local' | 'online' | null;
  model?: string | null;
  enabled: boolean;
  last_run_at: string | null;
  next_run_at: string | null;
  run_once_requested?: boolean;
  last_status?: string | null;
  last_error?: string | null;
  scheduler_blocked?: boolean;
}

export interface RoutineRun {
  run_id: number;
  routine_id: number;
  trigger_type: string;
  scheduled_for: string;
  started_at: string;
  finished_at: string | null;
  status: string;
  error: string | null;
  chat_id: number | null;
  chat_url: string | null;
}

interface CatalogModel {
  id: string;
  name: string;
  provider: string;
  local?: boolean;
}

type ScheduleMode = 'interval' | 'cron';
type AgentTypeChoice = '' | 'local' | 'online';

const NON_ONLINE_PROVIDERS = new Set(['offline', 'huggingface', 'self-hosted']);
const COMMON_TIMEZONES = [
  'UTC',
  'America/New_York',
  'America/Chicago',
  'America/Denver',
  'America/Los_Angeles',
  'Europe/London',
  'Europe/Berlin',
  'Asia/Tokyo',
  'Australia/Sydney',
];

function defaultTimeZone(): string {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
  } catch {
    return 'UTC';
  }
}

async function extractErrorMessage(response: Response, fallback: string): Promise<string> {
  const payload = await response.json().catch(() => null);
  if (payload && typeof payload === 'object') {
    if (Array.isArray(payload.detail) && payload.detail[0]?.msg) {
      return String(payload.detail[0].msg);
    }
    if (typeof payload.detail === 'string' && payload.detail) {
      return payload.detail;
    }
  }
  return response.statusText || fallback;
}

function formatTimestamp(value: string | null | undefined): string {
  if (!value) return 'Not scheduled';
  return new Date(value).toLocaleString();
}

const RoutinesSection: React.FC = () => {
  const [routines, setRoutines] = useState<Routine[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [editingId, setEditingId] = useState<number | null>(null);
  const [name, setName] = useState('');
  const [prompt, setPrompt] = useState('');
  const [scheduleMode, setScheduleMode] = useState<ScheduleMode>('interval');
  const [intervalMinutes, setIntervalMinutes] = useState(60);
  const [cronExpression, setCronExpression] = useState('0 9 * * 1-5');
  const [timezone, setTimezone] = useState(defaultTimeZone);
  const [agentType, setAgentType] = useState<AgentTypeChoice>('');
  const [model, setModel] = useState('');
  const [saving, setSaving] = useState(false);

  const [providers, setProviders] = useState<Record<string, CatalogModel[]>>({});
  const [expandedHistory, setExpandedHistory] = useState<Record<number, boolean>>({});
  const [runsByRoutine, setRunsByRoutine] = useState<Record<number, RoutineRun[]>>({});
  const [loadingHistory, setLoadingHistory] = useState<Record<number, boolean>>({});

  const refreshing = useRef(false);
  const refreshPending = useRef(false);

  const timezoneOptions = useMemo(() => {
    const detected = defaultTimeZone();
    return Array.from(new Set([detected, ...COMMON_TIMEZONES]));
  }, []);

  const fetchRoutines = useCallback(async (quiet = false): Promise<void> => {
    if (!quiet) setError(null);
    if (refreshing.current) {
      refreshPending.current = true;
      return;
    }
    refreshing.current = true;
    try {
      do {
        refreshPending.current = false;
        const response = await fetch('/api/v1/routines/');
        if (!response.ok) throw new Error(response.statusText);
        setRoutines(await response.json());
      } while (refreshPending.current);
    } catch (err) {
      if (!quiet) setError(err instanceof Error ? err.message : 'Failed to load routines');
    } finally {
      refreshing.current = false;
      setLoading(false);
      if (refreshPending.current) void fetchRoutines(true);
    }
  }, []);

  useEffect(() => {
    void fetchRoutines();
    const timer = window.setInterval(() => {
      if (!document.hidden) void fetchRoutines(true);
    }, 15000);
    return () => window.clearInterval(timer);
  }, [fetchRoutines]);

  useEffect(() => {
    let active = true;
    fetch('/api/v1/models/')
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => {
        if (active && data?.providers && typeof data.providers === 'object') {
          setProviders(data.providers);
        }
      })
      .catch(() => {
        // Optional catalog enhancement; default workspace model still works without it.
      });
    return () => {
      active = false;
    };
  }, []);

  const modelOptions = useMemo(() => {
    const options: Array<{ value: string; label: string }> = [];
    for (const [provider, models] of Object.entries(providers)) {
      if (!Array.isArray(models)) continue;
      const isLocalProvider = provider === 'offline';
      const isOnlineProvider = !NON_ONLINE_PROVIDERS.has(provider);
      if (agentType === 'local' && !isLocalProvider) continue;
      if (agentType === 'online' && !isOnlineProvider) continue;
      for (const entry of models) {
        const suffix = isLocalProvider ? 'local' : provider;
        options.push({
          value: entry.id,
          label: `${entry.name} (${suffix})`,
        });
      }
    }
    if (model && !options.some((opt) => opt.value === model)) {
      options.unshift({ value: model, label: model });
    }
    return options;
  }, [providers, agentType, model]);

  const resetForm = () => {
    setEditingId(null);
    setName('');
    setPrompt('');
    setScheduleMode('interval');
    setIntervalMinutes(60);
    setCronExpression('0 9 * * 1-5');
    setTimezone(defaultTimeZone());
    setAgentType('');
    setModel('');
  };

  const startEdit = (routine: Routine) => {
    setEditingId(routine.routine_id);
    setName(routine.name);
    setPrompt(routine.prompt);
    if (routine.cron_expression) {
      setScheduleMode('cron');
      setCronExpression(routine.cron_expression);
      setTimezone(routine.timezone || defaultTimeZone());
    } else {
      setScheduleMode('interval');
      setIntervalMinutes(routine.interval_minutes);
      setTimezone(routine.timezone || defaultTimeZone());
    }
    setAgentType((routine.agent_type as AgentTypeChoice) || '');
    setModel(routine.model || '');
    setError(null);
  };

  const formValid = Boolean(
    name.trim()
      && prompt.trim()
      && (scheduleMode === 'interval'
        ? Number.isInteger(intervalMinutes) && intervalMinutes >= 5 && intervalMinutes <= 10080
        : cronExpression.trim().length > 0 && timezone.trim().length > 0)
  );

  const saveRoutine = async () => {
    if (!formValid) return;
    try {
      setSaving(true);
      setError(null);
      const isEditing = editingId !== null;
      const original = isEditing
        ? routines.find((item) => item.routine_id === editingId) || null
        : null;
      const payload: Record<string, unknown> = {
        name: name.trim(),
        prompt: prompt.trim(),
      };
      if (isEditing && original) {
        if (scheduleMode === 'cron') {
          const nextCron = cronExpression.trim();
          const nextTz = timezone.trim();
          if (nextCron !== (original.cron_expression || '')) {
            payload.cron_expression = nextCron;
          }
          if (nextTz !== (original.timezone || 'UTC')) {
            payload.timezone = nextTz;
          }
        } else {
          if (original.cron_expression !== null) {
            payload.cron_expression = null;
          }
          if (intervalMinutes !== original.interval_minutes) {
            payload.interval_minutes = intervalMinutes;
          }
          if (original.cron_expression !== null && (original.timezone || 'UTC') !== 'UTC') {
            payload.timezone = 'UTC';
          }
        }
        const nextAgentType = agentType || null;
        if (nextAgentType !== (original.agent_type ?? null)) {
          payload.agent_type = nextAgentType;
        }
        const nextModel = model.trim() || null;
        if (nextModel !== (original.model ?? null)) {
          payload.model = nextModel;
        }
      } else {
        if (scheduleMode === 'cron') {
          payload.cron_expression = cronExpression.trim();
          payload.timezone = timezone.trim();
        } else {
          payload.interval_minutes = intervalMinutes;
          if (isEditing) {
            payload.cron_expression = null;
            payload.timezone = 'UTC';
          }
        }
        if (agentType) {
          payload.agent_type = agentType;
        } else if (isEditing) {
          payload.agent_type = null;
        }
        if (model.trim()) {
          payload.model = model.trim();
        } else if (isEditing) {
          payload.model = null;
        }
      }

      const response = await fetch(
        isEditing ? `/api/v1/routines/${editingId}` : '/api/v1/routines/',
        {
          method: isEditing ? 'PUT' : 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        }
      );
      if (!response.ok) {
        throw new Error(
          await extractErrorMessage(
            response,
            isEditing ? 'Failed to update routine' : 'Failed to create routine'
          )
        );
      }
      resetForm();
      await fetchRoutines();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save routine');
    } finally {
      setSaving(false);
    }
  };

  const toggleRoutine = async (routine: Routine, enabled: boolean) => {
    try {
      const response = await fetch(`/api/v1/routines/${routine.routine_id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled }),
      });
      if (!response.ok) {
        throw new Error(await extractErrorMessage(response, 'Failed to update routine'));
      }
      await fetchRoutines();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update routine');
    }
  };

  const removeRoutine = async (routine: Routine) => {
    if (!window.confirm(`Delete routine "${routine.name}"?`)) return;
    try {
      const response = await fetch(`/api/v1/routines/${routine.routine_id}`, {
        method: 'DELETE',
      });
      if (!response.ok) {
        throw new Error(await extractErrorMessage(response, 'Failed to delete routine'));
      }
      if (editingId === routine.routine_id) {
        resetForm();
      }
      await fetchRoutines();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete routine');
    }
  };

  const runNow = async (routine: Routine) => {
    try {
      const response = await fetch(`/api/v1/routines/${routine.routine_id}/run_now`, {
        method: 'POST',
      });
      if (!response.ok) {
        throw new Error(await extractErrorMessage(response, 'Failed to schedule routine'));
      }
      await fetchRoutines();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to schedule routine');
    }
  };

  const fetchRunHistory = async (routineId: number) => {
    setLoadingHistory((prev) => ({ ...prev, [routineId]: true }));
    try {
      const response = await fetch(`/api/v1/routines/${routineId}/runs?limit=10`);
      if (!response.ok) {
        throw new Error(await extractErrorMessage(response, 'Failed to load run history'));
      }
      const runs: RoutineRun[] = await response.json();
      setRunsByRoutine((prev) => ({ ...prev, [routineId]: runs }));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load run history');
    } finally {
      setLoadingHistory((prev) => ({ ...prev, [routineId]: false }));
    }
  };

  const toggleHistory = (routineId: number) => {
    const willOpen = !expandedHistory[routineId];
    setExpandedHistory((prev) => ({ ...prev, [routineId]: willOpen }));
    if (willOpen) {
      void fetchRunHistory(routineId);
    }
  };

  return (
    <section className="settings-section">
      <header className="settings-section-header">
        <h3>Scheduled Routines</h3>
        <p>
          Recurring prompts the agent runs unattended. Tools that require approval are
          denied during routine runs; results appear as chat sessions.
        </p>
      </header>

      {error && <div className="notice notice-error">{error}</div>}
      {routines.some((routine) => routine.scheduler_blocked) && (
        <div role="alert">
          The scheduler is waiting for a stopped worker to exit. Further routines are paused.
        </div>
      )}

      <div className="settings-subsection">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
          <span className="settings-label">
            {editingId === null ? 'New Routine' : 'Edit Routine'}
          </span>
          {editingId !== null && (
            <button
              className="button button-secondary button-small"
              type="button"
              onClick={resetForm}
            >
              Cancel
            </button>
          )}
        </div>
        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-name">Name</label>
          <input
            id="routine-name"
            className="form-control"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Morning digest"
          />
        </div>
        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-prompt">Prompt</label>
          <textarea
            id="routine-prompt"
            className="form-control"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Summarize my uploaded documents that changed this week."
            rows={3}
          />
        </div>
        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-schedule-type">Schedule</label>
          <select
            id="routine-schedule-type"
            className="form-control"
            value={scheduleMode}
            onChange={(e) => setScheduleMode(e.target.value as ScheduleMode)}
          >
            <option value="interval">Fixed interval</option>
            <option value="cron">Cron expression</option>
          </select>
        </div>

        {scheduleMode === 'interval' ? (
          <div className="settings-field">
            <label className="settings-label" htmlFor="routine-interval">Interval (minutes)</label>
            <input
              id="routine-interval"
              className="form-control"
              type="number"
              min={5}
              max={10080}
              value={intervalMinutes}
              onChange={(e) => setIntervalMinutes(Number(e.target.value) || 60)}
            />
          </div>
        ) : (
          <>
            <div className="settings-field">
              <label className="settings-label" htmlFor="routine-cron">Cron expression</label>
              <input
                id="routine-cron"
                className="form-control"
                value={cronExpression}
                onChange={(e) => setCronExpression(e.target.value)}
                placeholder="0 9 * * 1-5"
              />
              <span className="settings-description">
                Five fields: minute hour day-of-month month day-of-week (e.g. 0 9 * * 1-5)
              </span>
            </div>
            <div className="settings-field">
              <label className="settings-label" htmlFor="routine-timezone">Time zone</label>
              <input
                id="routine-timezone"
                className="form-control"
                list="routine-timezone-options"
                value={timezone}
                onChange={(e) => setTimezone(e.target.value)}
                placeholder="UTC"
              />
              <datalist id="routine-timezone-options">
                {timezoneOptions.map((tz) => (
                  <option key={tz} value={tz} />
                ))}
              </datalist>
            </div>
          </>
        )}

        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-agent-type">Runtime</label>
          <select
            id="routine-agent-type"
            className="form-control"
            value={agentType}
            onChange={(e) => {
              setAgentType(e.target.value as AgentTypeChoice);
              setModel('');
            }}
          >
            <option value="">Workspace default</option>
            <option value="local">Local</option>
            <option value="online">Online</option>
          </select>
        </div>

        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-model">Model</label>
          <select
            id="routine-model"
            className="form-control"
            value={model}
            onChange={(e) => setModel(e.target.value)}
          >
            <option value="">Use workspace default</option>
            {modelOptions.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </div>

        <button
          className="button"
          onClick={saveRoutine}
          disabled={saving || !formValid}
        >
          {saving
            ? (editingId === null ? 'Creating...' : 'Saving...')
            : (editingId === null ? 'Create Routine' : 'Save Changes')}
        </button>
      </div>

      <div className="settings-subsection">
        <span className="settings-label">Your Routines</span>
        {loading ? (
          <div className="empty-state compact">Loading routines...</div>
        ) : routines.length === 0 ? (
          <div className="empty-state compact">No routines yet.</div>
        ) : (
          routines.map((routine) => {
            const historyOpen = Boolean(expandedHistory[routine.routine_id]);
            const runs = runsByRoutine[routine.routine_id] || [];
            const historyLoading = Boolean(loadingHistory[routine.routine_id]);
            const runtimeLabel = [routine.agent_type, routine.model].filter(Boolean).join(' · ');

            return (
              <div
                key={routine.routine_id}
                data-testid={`routine-${routine.routine_id}`}
                className="settings-field"
                style={{
                  border: '1px solid var(--geist-color-border)',
                  borderRadius: 'var(--geist-radius-lg)',
                  padding: '10px 12px',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <strong>{routine.name}</strong>
                  {routine.cron_expression ? (
                    <span className="settings-description">
                      <code>{routine.cron_expression}</code> ({routine.timezone || 'UTC'})
                    </span>
                  ) : (
                    <span className="settings-description">every {routine.interval_minutes} min</span>
                  )}
                  {runtimeLabel && (
                    <span className="settings-description">{runtimeLabel}</span>
                  )}
                </div>
                <p className="settings-description" style={{ marginTop: 4 }}>{routine.prompt}</p>
                {routine.next_run_at && (
                  <p className="settings-description">
                    Next run: {formatTimestamp(routine.next_run_at)}
                  </p>
                )}
                {routine.run_once_requested && (
                  <p className="settings-description">Queued for the next scheduler check.</p>
                )}
                {routine.last_status && (
                  <p className="settings-description">Last run: {routine.last_status}</p>
                )}
                {routine.last_error && (
                  <p className="settings-description">{routine.last_error}</p>
                )}
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginTop: 8 }}>
                  <SettingsToggle
                    label="Enabled"
                    checked={routine.enabled}
                    onChange={(value) => toggleRoutine(routine, value)}
                  />
                  <button
                    className="button button-secondary button-small"
                    onClick={() => runNow(routine)}
                  >
                    Run Now
                  </button>
                  <button
                    className="button button-secondary button-small"
                    onClick={() => startEdit(routine)}
                  >
                    Edit
                  </button>
                  <button
                    className="button button-secondary button-small"
                    onClick={() => toggleHistory(routine.routine_id)}
                  >
                    {historyOpen ? 'Hide History' : 'History'}
                  </button>
                  <button
                    className="button button-danger button-small"
                    onClick={() => removeRoutine(routine)}
                  >
                    Delete
                  </button>
                </div>

                {historyOpen && (
                  <div
                    data-testid={`routine-history-${routine.routine_id}`}
                    style={{
                      marginTop: 10,
                      paddingTop: 8,
                      borderTop: '1px solid var(--geist-color-border)',
                    }}
                  >
                    {historyLoading ? (
                      <p className="settings-description">Loading history...</p>
                    ) : runs.length === 0 ? (
                      <p className="settings-description">No runs yet.</p>
                    ) : (
                      <ul style={{ listStyle: 'none', padding: 0, margin: 0, display: 'grid', gap: 6 }}>
                        {runs.map((run) => (
                          <li key={run.run_id} className="settings-description">
                            <span>
                              <strong>{run.status}</strong> ({run.trigger_type}) ·{' '}
                              {formatTimestamp(run.started_at)}
                            </span>
                            {run.chat_id !== null && (
                              <>
                                {' · '}
                                <a href={run.chat_url || `/chat/${run.chat_id}`}>Open chat</a>
                              </>
                            )}
                            {run.error && <div>{run.error}</div>}
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </section>
  );
};

export default RoutinesSection;
