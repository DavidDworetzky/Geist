import { useState } from 'react';
import { Controls, danger, primary, secondary } from './api';

type SigningKey = { id: string; secret: string };
const identifier = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$/;

export default function EventControl({ state, busy, act }: Controls) {
  const [signingKey, setSigningKey] = useState<SigningKey | null>(null);
  const [sender, setSender] = useState('');
  const [type, setType] = useState('');
  const [binding, setBinding] = useState('');
  const selected = state.routines.find(item => item.binding === binding);
  const canStart = state.events.some(source => source.active);
  const canCreate = selected && identifier.test(sender) && identifier.test(type);
  return <article className="connections-card" aria-label="Signed events">
    <div className="connections-line">
      <h4>Signed events</h4>
      <span className="settings-description">{state.listening ? 'Listening on this device' : 'Listener off'}</span>
    </div>
    <p className="settings-description">
      A trusted local sender can queue a fixed routine. Its event data is discarded.
      The listener runs only until you stop it or exit. Each start chooses a new local port.
    </p>
    {state.events.length > 0 && <div className="connections-line">
      <button type="button" className={state.listening ? danger : secondary}
        disabled={busy || (!state.listening && !canStart)}
        onClick={() => act(state.listening ? '/events/stop' : '/events/start')}>
        {state.listening ? 'Stop listener' : 'Start local listener'}
      </button>
      <span className="settings-description">Stopping keeps queued events. Revoke a source to cancel its pending events.</span>
    </div>}
    {state.events.map(source => (
      <div className="connections-review" key={source.id}>
        <strong>{source.sender} · {source.type}</strong>
        <span>{source.name} · Routine #{source.routine_id}</span>
        {!source.active
          ? <span role="status">Routine changed or paused. Review it and create a new source.</span>
          : <code className="connections-code">{state.port ? 'http://127.0.0.1:' + state.port : ''}/events/{source.id}</code>}
        {source.id === signingKey?.id && <>
          <strong>Save this signing key now. It is shown once.</strong>
          <code className="connections-code">{signingKey.secret}</code>
          <div className="connections-line">
            <button type="button" className={secondary} onClick={() => setSigningKey(null)}>Hide signing key</button>
          </div>
        </>}
        <div className="connections-line">
          <button type="button" disabled={busy} className={danger}
            onClick={() => act('/events/revoke', { id: source.id }, () => {
              if (source.id === signingKey?.id) setSigningKey(null);
            })}>Revoke source</button>
        </div>
      </div>
    ))}
    <details>
      <summary>How to sign an event</summary>
      <div className="connections-stack">
        <p className="settings-description">
          POST UTF-8 JSON to the displayed URL. Include a unique ID, exact sender and type. Use up to 16 KiB and eight events per minute per source.
        </p>
        <code className="connections-code">{'{"id":"report-42","sender":"local.fixture","type":"report.ready"}'}</code>
        <p className="settings-description">
          Send Unix seconds in X-Geist-Timestamp within five minutes of local time. Use the source ID from the URL,
          the timestamp and the exact body bytes to build the following input.
        </p>
        <code className="connections-code">v1.&lt;source ID&gt;.&lt;timestamp&gt;.&lt;JSON bytes&gt;</code>
        <p className="settings-description">
          Use HMAC-SHA256 with the signing key as plain UTF-8. Send X-Geist-Signature as v1= followed by the lowercase hexadecimal digest.
        </p>
      </div>
    </details>
    <div className="connections-stack">
      <h5>Add an event source</h5>
      {state.routines.length === 0 ? <p className="settings-description">Enable an approved routine to connect a source.</p> : <>
        <div className="connections-grid">
          <label className="settings-field">
            <span className="settings-label">Sender</span>
            <input className="form-control" disabled={busy} maxLength={64} value={sender} placeholder="local.fixture"
              onChange={event => setSender(event.target.value)} />
          </label>
          <label className="settings-field">
            <span className="settings-label">Event type</span>
            <input className="form-control" disabled={busy} maxLength={64} value={type} placeholder="report.ready"
              onChange={event => setType(event.target.value)} />
          </label>
        </div>
        <label className="settings-field">
          <span className="settings-label">Approved routine</span>
          <select className="form-control" value={selected ? binding : ''} disabled={busy}
            onChange={event => setBinding(event.target.value)}>
            <option value="">Choose a routine</option>
            {state.routines.map(item => <option key={item.id} value={item.binding}>{item.name} · #{item.id}</option>)}
          </select>
        </label>
        {selected && <div className="connections-review">
          <pre dir="auto">{selected.prompt}</pre>
          <span>{selected.access === 'read_only' ? 'Read only' : 'Workspace access'} · Up to {selected.max_turns} turns and {selected.max_tools} tool calls</span>
          <span>Tools · {selected.tools == null ? 'Routine defaults' : selected.tools.join(', ') || 'None'}</span>
          <span>Recipients · {selected.recipients == null ? 'Routine defaults' : selected.recipients.join(', ') || 'None'}</span>
          <p className="settings-description">Anyone with this key can trigger the approved routine when the listener is running.</p>
        </div>}
        {((sender && !identifier.test(sender)) || (type && !identifier.test(type))) && <p className="settings-description">
          Start with a letter or number. You can also use periods, colons, underscores and hyphens.
        </p>}
        <div className="connections-line">
          <button type="button" className={primary} disabled={busy || !canCreate || !!signingKey} onClick={() => {
            if (!selected) return;
            act<SigningKey>('/events', { sender, type, routine_id: selected.id, binding }, key => {
              setSigningKey(key);
              setSender('');
              setType('');
              setBinding('');
            });
          }}>Authorize event source</button>
        </div>
      </>}
    </div>
  </article>;
}
