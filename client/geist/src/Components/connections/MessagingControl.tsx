import { useRef, useState } from 'react';
import { Controls, danger, Destination, Pair, Preview, primary, secondary } from './api';

function Recipient({ target }: { target: Destination }) {
  return <strong>
    {target.username && '@' + target.username + ' · '}Private chat {target.recipient}
    {target.thread != null && ' · Topic ' + target.thread}
  </strong>;
}

function Digests({ state, act, busy, pair }: Controls & { pair: Pair }) {
  const [reference, setReference] = useState('');
  const [attachment, setAttachment] = useState(false);
  const [review, setReview] = useState<Preview | null>(null);
  const selected = state.digests.find(item => item.reference === reference);
  const approved = review && review.id === pair.id && review.reference === reference && review.attachment === attachment;
  return <div className="connections-stack">
    <h5>Send a routine digest</h5>
    {state.digests.length === 0 ? (
      <p className="settings-description">Recent public results appear here. Private and local-only chats stay on this device.</p>
    ) : <>
      <label className="settings-field">
        <span className="settings-label">Completed result</span>
        <select className="form-control" value={reference} disabled={busy}
          onChange={event => { setReference(event.target.value); setReview(null); }}>
          <option value="">Choose a result</option>
          {state.digests.map(item => <option key={item.reference} value={item.reference}>
            {item.name} · Run #{item.run_id}
            {item.status === 'sent' ? ' · Sent' : item.status === 'unknown' ? ' · Delivery uncertain' : ''}
          </option>)}
        </select>
      </label>
      {selected?.status ? <p role="status" className="settings-description">
        {selected.status === 'sent'
          ? 'Telegram confirmed delivery.'
          : 'Delivery is uncertain. Check Telegram. Geist will not send this result again.'}
      </p> : <>
        <div className="connections-line">
          <label>
            <input type="checkbox" disabled={busy} checked={attachment}
              onChange={event => { setAttachment(event.target.checked); setReview(null); }} />
            {' '}Attach as digest.txt
          </label>
          <button type="button" className={secondary} disabled={busy || !selected}
            onClick={() => act<Preview>('/digest/preview', { id: pair.id, reference, attachment }, setReview)}>
            Preview digest
          </button>
        </div>
        {approved && selected && <div className="connections-review">
          <Recipient target={review.destination} />
          <span className="settings-description">{attachment ? 'digest.txt · UTF-8' : 'Plain text'} · Telegram</span>
          <pre dir="auto">{review.text}</pre>
          <div className="connections-line">
            <button type="button" className={primary} disabled={busy}
              onClick={() => {
                setReview(null);
                act('/digest/send', { id: pair.id, reference, attachment, expiry: review.expiry, proof: review.proof });
              }}>Approve and send</button>
            <button type="button" className={secondary} disabled={busy} onClick={() => setReview(null)}>Cancel</button>
          </div>
        </div>}
      </>}
    </>}
  </div>;
}

export default function MessagingControl(props: Controls) {
  const { state, act, busy } = props;
  const { pair, paired, inbound, messaging_allowed: allowed } = state;
  const [command, setCommand] = useState<{ id: string; command: string } | null>(null);
  const [hasToken, setHasToken] = useState(false);
  const token = useRef<HTMLInputElement>(null);
  const expired = pair && Date.now() >= pair.expires_at * 1000;
  return <article className="connections-card" aria-label="Telegram">
    <div className="connections-line">
      <h4>Telegram</h4>
      <span className="settings-description">{paired ? 'Paired' : pair ? 'Awaiting confirmation' : 'Disconnected'}</span>
    </div>
    {!allowed && <p className="settings-description">Messaging is off in this privacy mode. It requires Standard mode.</p>}
    {!pair && allowed && <>
      <p className="settings-description">
        Use a dedicated bot. Geist checks its identity with Telegram and saves the token in your credential store.
        The bot can serve one profile and one private chat.
      </p>
      <label className="settings-field">
        <span className="settings-label">Bot token</span>
        <input type="password" className="form-control" ref={token} autoComplete="off" disabled={busy}
          onChange={event => setHasToken(Boolean(event.target.value.trim()))} />
      </label>
      <div className="connections-line">
        <button type="button" className={primary} disabled={!hasToken || busy}
          onClick={() => {
            const value = token.current?.value.trim();
            if (!value || !token.current) return;
            token.current.value = '';
            setHasToken(false);
            act<{ id: string; command: string }>('/pair', { token: value }, setCommand);
          }}>Begin pairing</button>
      </div>
    </>}
    {pair && <div className="connections-line">
      <strong>@{pair.bot}</strong>
      <button type="button" className={danger} disabled={busy}
        onClick={() => { setCommand(null); act('/disconnect'); }}>Disconnect</button>
    </div>}
    {pair && allowed && !paired && (
      expired ? <p role="status">Pairing expired. Disconnect to start again.</p>
      : pair.destination ? <div className="connections-review">
        <Recipient target={pair.destination} />
        <p className="settings-description">Confirm only if this is your private chat. You can disconnect at any time.</p>
        <div className="connections-line">
          <button type="button" disabled={busy} className={primary}
            onClick={() => act('/pair/confirm', {
              id: pair.id, recipient: pair.destination?.recipient, thread: pair.destination?.thread,
            }, () => setCommand(null))}>Confirm private chat</button>
        </div>
      </div> : <>
        {command?.id === pair.id ? <>
          <p className="settings-description">Send this one-time command to @{pair.bot} in a private chat within five minutes.</p>
          <code className="connections-code">{command.command}</code>
        </> : <p className="settings-description">Already sent the command? Check for your message. Otherwise disconnect to get a new code.</p>}
        <div className="connections-line">
          <button type="button" className={secondary} disabled={busy} onClick={() => act('/pair/check', { id: pair.id })}>
            Check for my message
          </button>
        </div>
      </>
    )}
    {paired && pair?.destination && <>
      <Recipient target={pair.destination} />
      {allowed && <>
        <Digests key={pair.id} pair={pair} {...props} />
        <div className="connections-stack">
          <h5>Private replies</h5>
          <p className="settings-description">
            New messages use your local model without tools or memory. Geist saves the conversation and sends replies
            to this chat through Telegram until you stop or exit.
          </p>
          {state.error && <p role="alert" className="notice notice-error">{state.error}</p>}
          <div className="connections-line">
            <button type="button" className={inbound ? danger : secondary} disabled={busy}
              onClick={() => inbound ? act('/inbound/stop') : act('/inbound/start', { id: pair.id })}>
              {inbound ? 'Stop private replies' : 'Enable private replies'}
            </button>
            {pair.chat_id != null && <a href={'/chat/' + pair.chat_id}>Open conversation</a>}
          </div>
        </div>
      </>}
    </>}
  </article>;
}
