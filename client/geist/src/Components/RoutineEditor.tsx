import { useEffect, useState } from 'react';

import { requestRoutine, Routine } from './routineApi';
import RoutineLimits, { limitsPayload, readLimits, validLimits } from './RoutineLimits';
import RoutineSchedule, { readSchedule, schedulePayload, validSchedule } from './RoutineSchedule';
import { RoutineSources } from './RoutineSources';
import SkillPicker, { SkillPin } from './SkillPicker';

type AgentType = '' | 'local' | 'online';

interface CatalogModel {
  id: string;
  name: string;
}

const nonOnlineProviders = new Set(['offline', 'huggingface', 'self-hosted']);

function useModels(agentType: AgentType, selected: string) {
  const [providers, setProviders] = useState<Record<string, CatalogModel[]>>({});
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/v1/models/', { signal: controller.signal })
      .then(response => response.ok ? response.json() : null)
      .then(data => {
        if (!controller.signal.aborted && data?.providers) setProviders(data.providers);
      })
      .catch(() => { /* Workspace defaults remain available. */ });
    return () => controller.abort();
  }, []);

  const models: CatalogModel[] = [];
  for (const [provider, entries] of Object.entries(providers)) {
    if (!Array.isArray(entries)) continue;
    if (agentType === 'local' && provider !== 'offline') continue;
    if (agentType === 'online' && nonOnlineProviders.has(provider)) continue;
    for (const entry of entries) {
      const suffix = provider === 'offline' ? 'local' : provider;
      models.push({ id: entry.id, name: entry.name + ' (' + suffix + ')' });
    }
  }
  if (selected && !models.some(model => model.id === selected)) {
    models.unshift({ id: selected, name: selected });
  }
  return models;
}

interface Props {
  original: Routine | null;
  routines: Routine[];
  onCancel: () => void;
  onSaved: () => void;
}

export default function RoutineEditor({ original, routines, onCancel, onSaved }: Props) {
  const [name, setName] = useState(original?.name ?? '');
  const [prompt, setPrompt] = useState(original?.prompt ?? '');
  const [schedule, setSchedule] = useState(() => readSchedule(original));
  const [limits, setLimits] = useState(() => readLimits(original));
  const [agentType, setAgentType] = useState<AgentType>(original?.agent_type ?? '');
  const [model, setModel] = useState(original?.model ?? '');
  const [skill, setSkill] = useState<SkillPin | null>(
    original?.skill_id && original.skill_revision
      ? { skill_id: original.skill_id, revision: original.skill_revision }
      : null
  );
  const [pageUrl, setPageUrl] = useState(original?.page_url ?? '');
  const [pageApproved, setPageApproved] = useState(Boolean(original?.page_url));
  const [predecessor, setPredecessor] = useState(original?.predecessor_routine_id ?? null);
  const [predecessorApproved, setPredecessorApproved] = useState(Boolean(original?.predecessor_routine_id));
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const models = useModels(agentType, model);
  const hasSources = Boolean(pageUrl.trim() || predecessor);
  const valid = name.trim() && prompt.trim() && validSchedule(schedule, original)
    && validLimits(limits) && (!pageUrl.trim() || pageApproved) && (!predecessor || predecessorApproved);

  function changeModel(value: string) {
    setModel(value);
    setPageApproved(false);
    setPredecessorApproved(false);
  }

  const save = async () => {
    if (!valid || saving) return;
    const payload: Record<string, unknown> = { name: name.trim(), prompt: prompt.trim() };
    const before: Record<string, unknown> = {
      ...schedulePayload(readSchedule(original), original),
      ...limitsPayload(readLimits(original)),
      page_url: original?.page_url ?? null,
      predecessor_routine_id: original?.predecessor_routine_id ?? null,
      agent_type: original?.agent_type ?? null,
      model: original?.model ?? null,
    };
    const values = {
      ...schedulePayload(schedule, original),
      ...limitsPayload(limits),
      page_url: pageUrl.trim() || null,
      predecessor_routine_id: predecessor,
      agent_type: agentType || null,
      model: model || null,
    };
    for (const [key, value] of Object.entries(values)) {
      if (JSON.stringify(value) !== JSON.stringify(before[key])) payload[key] = value;
    }
    if (!original && schedule.mode === 'interval') payload.interval_minutes = schedule.minutes;
    if (!original?.cron_expression && schedule.mode === 'cron') payload.timezone = values.timezone;
    // Leaving a one-shot resets its implicit total unless we send the new limit explicitly.
    if (original?.run_at && schedule.mode !== 'once') payload.repeat_count = values.repeat_count;
    if (skill?.skill_id !== (original?.skill_id ?? undefined)
      || skill?.revision !== (original?.skill_revision ?? undefined)) {
      payload.skill_id = skill?.skill_id ?? null;
      payload.skill_revision = skill?.revision ?? null;
    }
    if (values.page_url) payload.page_approved = pageApproved;
    if (values.predecessor_routine_id) payload.predecessor_approved = predecessorApproved;
    if (original && ['page_url', 'predecessor_routine_id', 'agent_type', 'model'].some(key => key in payload)) {
      payload.expected_source_revision = original.source_revision ?? 0;
    }

    try {
      setSaving(true);
      setError('');
      await requestRoutine(original ? String(original.routine_id) : '', original ? 'PUT' : 'POST', payload);
      onSaved();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save routine.');
      setSaving(false);
    }
  };

  return (
    <div className="settings-subsection">
      <div className="settings-subsection-header">
        <span className="settings-label">{original ? 'Edit Routine' : 'New Routine'}</span>
        {original && (
          <button className="button button-secondary button-small" type="button" onClick={onCancel}
            disabled={saving}>Cancel</button>
        )}
      </div>
      <div className="settings-field">
        <label className="settings-label" htmlFor="routine-name">Name</label>
        <input id="routine-name" className="form-control" maxLength={200} autoFocus={Boolean(original)}
          value={name} onChange={event => setName(event.target.value)} placeholder="Morning digest" />
      </div>
      <SkillPicker value={skill} onChange={setSkill} disabled={saving} />
      <div className="settings-field">
        <label className="settings-label" htmlFor="routine-prompt">Prompt</label>
        <textarea id="routine-prompt" className="form-control" maxLength={8000} rows={3}
          value={prompt} onChange={event => setPrompt(event.target.value)}
          placeholder="Summarize my uploaded documents that changed this week." />
      </div>
      <RoutineSchedule value={schedule} original={original} onChange={setSchedule} />
      <div className="routine-grid">
        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-agent-type">Runtime</label>
          <select id="routine-agent-type" className="form-control" value={agentType}
            onChange={event => {
              setAgentType(event.target.value as AgentType);
              changeModel('');
            }}>
            <option value="">Workspace default</option>
            <option value="local">Local</option>
            <option value="online">Online</option>
          </select>
        </div>
        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-model">Model</label>
          <select id="routine-model" className="form-control" value={model}
            onChange={event => changeModel(event.target.value)}>
            <option value="">Use workspace default</option>
            {models.map(entry => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
          </select>
        </div>
      </div>
      {hasSources && (
        <p className="settings-description">
          Changing the runtime or model requires fresh approval for each input.
          {!model && ' The workspace default follows future changes to your model settings.'}
        </p>
      )}
      <RoutineSources
        routineId={original?.routine_id ?? null}
        routines={routines}
        monitorUrl={pageUrl}
        predecessorRoutineId={predecessor}
        pageApproved={pageApproved}
        predecessorApproved={predecessorApproved}
        onMonitorUrlChange={setPageUrl}
        onPredecessorChange={setPredecessor}
        onPageApprovedChange={setPageApproved}
        onPredecessorApprovedChange={setPredecessorApproved}
      />
      <RoutineLimits value={limits} onChange={setLimits} hasSources={hasSources} />
      {original && !original.enabled && (
        <p className="settings-description">After saving, turn on Enabled to start this schedule.</p>
      )}
      {error && <div className="notice notice-error" role="alert">{error}</div>}
      <button type="button" className="button" onClick={save} disabled={saving || !valid}>
        {saving ? 'Saving…' : original ? 'Save Changes' : 'Create Routine'}
      </button>
    </div>
  );
}
