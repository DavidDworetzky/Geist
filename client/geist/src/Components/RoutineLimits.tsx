import { useEffect, useState } from 'react';

import type { Routine, RoutineAccess, RoutineAccount } from './routineApi';
import { emailList, scope, Scope, useConnectedAccounts, validEmailList } from './taskAccess';

export interface Limits {
  max_turns: number;
  max_tool_calls: number;
  timeout_seconds: number;
  toolMode: 'inherit' | 'none' | 'selected';
  tools: string[];
  readOnly: boolean;
  accountMode: Scope;
  accounts: RoutineAccount[];
  recipientMode: Scope;
  recipients: string;
}

interface CatalogTool {
  name: string;
  description?: string;
  enabled?: boolean;
  requires_per_call_approval?: boolean;
}

const fields = [
  { key: 'max_turns', label: 'Model turns', min: 1, max: 24 },
  { key: 'max_tool_calls', label: 'Tool calls', min: 0, max: 48 },
  { key: 'timeout_seconds', label: 'Time limit (seconds)', min: 5, max: 3600 },
] as const;

export function readLimits(routine: Routine | null): Limits {
  return {
    max_turns: routine?.max_turns ?? 8,
    max_tool_calls: routine?.max_tool_calls ?? 8,
    timeout_seconds: routine?.timeout_seconds ?? 300,
    toolMode: !routine?.allowed_tools ? 'inherit' : routine.allowed_tools.length ? 'selected' : 'none',
    tools: routine?.allowed_tools ?? [],
    readOnly: routine?.access?.profile === 'read_only',
    accountMode: scope(routine?.access?.accounts),
    accounts: routine?.access?.accounts ?? [],
    recipientMode: scope(routine?.access?.recipients),
    recipients: routine?.access?.recipients?.join(', ') ?? '',
  };
}

export function validLimits(value: Limits): boolean {
  return (value.toolMode !== 'selected' || value.tools.length > 0)
    && (value.accountMode !== 'selected' || (value.accounts.length > 0 && value.accounts.length <= 128))
    && (value.recipientMode !== 'selected' || validEmailList(emailList(value.recipients)))
    && fields.every(({ key, min, max }) =>
      Number.isInteger(value[key]) && value[key] >= min && value[key] <= max
    );
}

export function limitsPayload(value: Limits) {
  const access: RoutineAccess | null =
    !value.readOnly && value.accountMode === 'inherit' && value.recipientMode === 'inherit' ? null : {
      profile: value.readOnly ? 'read_only' : 'workspace',
      accounts: value.accountMode === 'inherit' ? null : value.accountMode === 'none' ? [] : value.accounts,
      recipients: value.recipientMode === 'inherit' ? null : value.recipientMode === 'none' ? [] : emailList(value.recipients),
    };
  return {
    max_turns: value.max_turns,
    max_tool_calls: value.max_tool_calls,
    timeout_seconds: value.timeout_seconds,
    allowed_tools: value.toolMode === 'inherit' ? null : value.toolMode === 'none' ? [] : value.tools,
    access,
  };
}

function AccountSelection({ pins, change }: {
  pins: RoutineAccount[];
  change: (accounts: RoutineAccount[]) => void;
}) {
  const { accounts, failed } = useConnectedAccounts();
  if (failed) return <p role="alert">Could not load accounts. Saved selections are unchanged.</p>;
  if (!accounts) return <p role="status">Loading connected accounts…</p>;
  const current = accounts.filter(account => account.version);
  const unmatched = pins.filter(pin => !current.some(item => item.id === pin.id && item.version === pin.version));
  const without = (id: number) => pins.filter(item => item.id !== id);
  return <>
    {current.length === 0 && <p className="settings-description">No enabled connections.</p>}
    {current.map(({ id, label, version }) => {
      const selected = pins.some(item => item.id === id && item.version === version);
      return <label className="routine-row" key={id}>
        <input type="checkbox" checked={selected}
          onChange={() => change(selected ? without(id) : [...without(id), { id, version }])} />
        {label}
      </label>;
    })}
    {unmatched.map(pin => (
      <button type="button" className="button button-secondary button-small" key={pin.id}
        onClick={() => change(without(pin.id))}>Remove changed or unavailable connection #{pin.id}</button>
    ))}
    <p className="settings-description">
      Select 1 to 128 accounts. A changed or missing connection pauses the routine until reviewed.
    </p>
  </>;
}

export default function RoutineLimits({ value, onChange, hasSources }: {
  value: Limits;
  onChange: (value: Limits) => void;
  hasSources: boolean;
}) {
  const [tools, setTools] = useState<CatalogTool[] | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (value.toolMode !== 'selected') return;
    const controller = new AbortController();
    setFailed(false);
    setTools(null);
    fetch('/agent/tools', { signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw new Error();
        const result = await response.json();
        if (!Array.isArray(result.tools)) throw new Error();
        if (!controller.signal.aborted) setTools(result.tools);
      })
      .catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [value.toolMode]);

  const toggle = (name: string) => {
    const tools = value.tools.includes(name)
      ? value.tools.filter(item => item !== name)
      : [...value.tools, name];
    onChange({ ...value, tools });
  };
  const unavailable = value.tools.filter(name => !tools?.some(tool => tool.name === name));

  return (
    <details className="routine-details">
      <summary className="settings-label">Run limits and tool access</summary>
      <div className="routine-grid">
        {fields.map(({ key, label, min, max }) => (
          <label key={key} className="settings-field settings-label">
            {label}
            <input className="form-control" type="number" min={min} max={max}
              value={Number.isNaN(value[key]) ? '' : value[key]}
              onChange={event => onChange({ ...value, [key]: event.target.valueAsNumber })} />
          </label>
        ))}
      </div>
      <div className="settings-field">
        <label className="settings-label" htmlFor="routine-access">Tool access</label>
        <select id="routine-access" className="form-control" value={value.toolMode}
          onChange={event => onChange({ ...value, toolMode: event.target.value as Limits['toolMode'] })}>
          <option value="inherit">Follow workspace permissions</option>
          <option value="none">No tools</option>
          <option value="selected">Only selected tools</option>
        </select>
        <p className="settings-description">
          Workspace restrictions still apply. Tools that need your approval cannot run unattended.
          {hasSources && ' All tools stay disabled while this routine uses a page or another result.'}
          {value.max_tool_calls === 0 && ' A zero call limit blocks all tool calls.'}
        </p>
        {value.toolMode === 'selected' && <>
          {failed && <p role="alert">Could not load the tool catalog. Your selections are preserved.</p>}
          {!failed && !tools && <p className="settings-description">Loading tools…</p>}
          {tools && !tools.length && <p className="settings-description">No tools available.</p>}
          {tools && tools.length > 0 && (
            <div className="settings-file-list">
              {tools.map(tool => {
                const selected = value.tools.includes(tool.name);
                const blocked = tool.enabled === false || tool.requires_per_call_approval;
                return (
                  <label key={tool.name} className={'settings-file-option' + (selected ? ' selected' : '')}>
                    <input type="checkbox" checked={selected} disabled={blocked && !selected}
                      onChange={() => toggle(tool.name)} />
                    <span title={tool.description}>
                      {tool.name}{blocked ? ' · unavailable unattended' : ''}
                    </span>
                  </label>
                );
              })}
            </div>
          )}
          {(tools || failed) && unavailable.map(name => (
            <button className="button button-secondary button-small" key={name} type="button"
              onClick={() => toggle(name)}>Remove unavailable tool {name}</button>
          ))}
          {!value.tools.length && <p className="settings-description">Choose at least one tool.</p>}
        </>}
        <label className="routine-row">
          <input type="checkbox" checked={value.readOnly}
            onChange={event => onChange({ ...value, readOnly: event.target.checked })} />
          Read-only tools
        </label>
      </div>
      <div className="routine-grid">
        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-accounts">Connected accounts</label>
          <select id="routine-accounts" className="form-control" value={value.accountMode}
            onChange={event => onChange({ ...value, accountMode: event.target.value as Scope })}>
            <option value="inherit">Use workspace settings</option>
            <option value="none">Block all connections</option>
            <option value="selected">Only selected accounts</option>
          </select>
          {value.accountMode === 'selected' && <AccountSelection pins={value.accounts}
            change={accounts => onChange({ ...value, accounts })} />}
        </div>
        <div className="settings-field">
          <label className="settings-label" htmlFor="routine-writes">External writes</label>
          <select id="routine-writes" className="form-control" value={value.recipientMode}
            onChange={event => onChange({ ...value, recipientMode: event.target.value as Scope })}>
            <option value="inherit">Use workspace settings</option>
            <option value="none">Block external writes</option>
            <option value="selected">Only to listed recipients</option>
          </select>
          {value.recipientMode === 'selected' && <>
            <label className="settings-label" htmlFor="routine-recipients">Allowed email addresses</label>
            <textarea id="routine-recipients" className="form-control" rows={2} autoComplete="off"
              value={value.recipients} onChange={event => onChange({ ...value, recipients: event.target.value })} />
            <p className="settings-description">Enter 1 to 128 addresses, including all copied recipients.
              Writes to unknown recipients are blocked.</p>
          </>}
          {value.readOnly && <p className="settings-description">Read-only mode blocks all writes.</p>}
        </div>
      </div>
    </details>
  );
}
