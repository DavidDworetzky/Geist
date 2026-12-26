import { FormEvent, useState } from 'react';
import type { TurnOptions as Options } from '../chatTypes';
import TurnDialog from './TurnDialog';
import { emailList, scope, useConnectedAccounts, validEmailList } from './taskAccess';

interface Props {
  value?: Options;
  disabled: boolean;
  onChange: (options?: Options) => void;
}

const profiles = { workspace: 'Workspace permissions', read_only: 'Read only', no_tools: 'No tools' };

function Connections({ initial }: { initial?: number[] }) {
  const { accounts, failed } = useConnectedAccounts();
  if (failed) return <p role="alert">Could not load connected accounts. Reopen to try again.</p>;
  if (!accounts) return <p role="status">Loading connected accounts…</p>;
  if (!accounts.length) return <p>No enabled connections.</p>;
  return <fieldset>
    <legend>Allowed accounts</legend>
    {accounts.map(row => <label key={row.id}>
      <input type="checkbox" name="account" value={row.id} defaultChecked={initial?.includes(row.id)} />
      {row.label}
    </label>)}
  </fieldset>;
}

const limits = [
  ['max_turns', 'Maximum turns', 1, 200],
  ['max_tool_calls', 'Maximum tool calls', 0, 256],
  ['timeout_seconds', 'Time limit (seconds)', 1, 3600],
] as const;

export default function TurnOptions({ value, disabled, onChange }: Props) {
  const [open, setOpen] = useState(false);
  const [error, setError] = useState('');
  const [profile, setProfile] = useState<Options['profile']>('workspace');
  const [connections, setConnections] = useState('inherit');
  const [recipients, setRecipients] = useState('inherit');

  const edit = () => {
    setError('');
    setProfile(value?.profile ?? 'workspace');
    setConnections(scope(value?.allowed_accounts));
    setRecipients(scope(value?.allowed_recipients));
    setOpen(true);
  };

  const apply = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const next: Options = { profile: data.get('profile') as Options['profile'] };
    for (const [name, label, min, max] of limits) {
      const raw = data.get(name);
      if (raw === '') continue;
      const number = Number(raw);
      if (!Number.isInteger(number) || number < min || number > max) {
        setError(label + ' must be a whole number from ' + min + ' to ' + max + '.');
        return;
      }
      next[name] = number;
    }
    if (profile !== 'no_tools') {
      if (connections === 'none') next.allowed_accounts = [];
      if (connections === 'selected') {
        const ids = data.getAll('account').map(Number);
        if (!ids.length || ids.length > 128) {
          setError('Select between 1 and 128 connected accounts.');
          return;
        }
        next.allowed_accounts = ids;
      }
      const tools = String(data.get('tools') ?? '').trim();
      if (tools) {
        const names = Array.from(new Set(tools.split(/[,\s]+/).filter(Boolean)));
        if (!names.length || names.length > 256 || names.some(name => name.length > 256)) {
          setError('Enter up to 256 exact tool names.');
          return;
        }
        next.allowed_tools = names;
      }
      if (profile === 'workspace' && recipients !== 'inherit') {
        const names = emailList(String(data.get('recipients') ?? ''));
        if (recipients === 'selected' && !validEmailList(names)) {
          setError('Enter between 1 and 128 email addresses.');
          return;
        }
        next.allowed_recipients = recipients === 'none' ? [] : names;
      }
    }
    onChange(next.profile === 'workspace' && Object.keys(next).length === 1 ? undefined : next);
    setOpen(false);
  };

  return <>
    <button type="button" aria-haspopup="dialog" aria-pressed={Boolean(value)} disabled={disabled}
      onClick={edit}>
      {value ? (value.profile === 'workspace' ? 'Custom limits' : profiles[value.profile]) + ' · next turn' : 'Run options'}
    </button>
    {open && <TurnDialog title="Run options" onClose={() => setOpen(false)}>
      <form className="turn-fields" onSubmit={apply}>
        <p>Applies to your next text request only. Leave a field blank to use workspace limits.</p>
        <label>Tool access
          <select name="profile" value={profile} onChange={event => setProfile(event.target.value as Options['profile'])}>
            {Object.entries(profiles).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
          </select>
        </label>
        {limits.map(([name, label, min, max]) => <label key={name}>{label}
          <input name={name} type="number" step="1" min={min} max={max}
            defaultValue={value?.[name]} placeholder={min + '–' + max} />
        </label>)}
        {profile !== 'no_tools' && <details open={Boolean(value?.allowed_accounts || value?.allowed_recipients || value?.allowed_tools)}>
          <summary>Limit tools, connections and recipients</summary>
          <div className="turn-fields">
            <p>These limits can only narrow existing permissions. Approval rules still apply.</p>
            <label>Allowed tool names
              <input name="tools" placeholder="Exact names, separated by commas"
                defaultValue={value?.allowed_tools?.join(', ')} />
            </label>
            <label>Connected accounts
              <select value={connections} onChange={event => setConnections(event.target.value)}>
                <option value="inherit">Use workspace settings</option>
                <option value="none">Block all connections</option>
                <option value="selected">Only selected accounts</option>
              </select>
            </label>
            {connections === 'selected' && <Connections initial={value?.allowed_accounts} />}
            {profile === 'workspace' && <>
              <label>External writes
                <select value={recipients} onChange={event => setRecipients(event.target.value)}>
                  <option value="inherit">Use workspace settings</option>
                  <option value="none">Block external writes</option>
                  <option value="selected">Only to listed recipients</option>
                </select>
              </label>
              {recipients === 'selected' && <>
                <label>Allowed email addresses
                  <textarea name="recipients" rows={2} autoComplete="off"
                    defaultValue={value?.allowed_recipients?.join(', ')} />
                </label>
                <small>Writes with unknown recipients are blocked. Include all copied addresses.</small>
              </>}
            </>}
          </div>
        </details>}
        {error && <p role="alert">{error}</p>}
        <div className="turn-actions">
          <button type="button" onClick={() => { onChange(undefined); setOpen(false); }}>Reset</button>
          <button type="submit" className="button" disabled={disabled}>Apply to next turn</button>
        </div>
      </form>
    </TurnDialog>}
  </>;
}
