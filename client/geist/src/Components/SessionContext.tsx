import { useEffect, useRef, useState } from 'react';
import { ContextPolicy, HistorySelection, promptOnly, sessionRequest } from './sessionApi';

type Sources = 'recent' | 'decisions' | 'goal' | 'summary';

interface Preview {
  digest: string;
  sources: Record<Sources, number>;
  summary: string;
  history_chars: number;
  base_prompt_chars: number;
  used: number;
  retained: number[];
}

interface Props extends HistorySelection {
  chatId: number;
  policy: ContextPolicy;
  composerLength: number;
  running: boolean;
  onSave: (body: (ContextPolicy & { digest: string }) | null) => void;
}

const labels: Record<Sources, string> = {
  recent: 'Recent turns',
  decisions: 'Pending decisions and tools',
  goal: 'Goal and constraints',
  summary: 'Earlier excerpts',
};

export default function SessionContext({
  chatId, policy, turns, first, onEarlier, loadingEarlier, running, onSave, composerLength,
}: Props) {
  const [budget, setBudget] = useState(String(policy.budget ?? 12000));
  const [recent, setRecent] = useState(String(policy.keep_recent ?? 3));
  const [excluded, setExcluded] = useState(policy.excluded);
  const [result, setResult] = useState<{ key: string; data: Preview; elapsed: number }>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const request = useRef<AbortController>();
  const body = { budget: Number(budget), keep_recent: Number(recent), excluded };
  const valid = Number.isInteger(body.budget) && body.budget >= 500 && body.budget <= 60000
    && Number.isInteger(body.keep_recent) && body.keep_recent >= 1 && body.keep_recent <= 8;
  const key = JSON.stringify([body, turns.length + first, turns[turns.length - 1]?.run_id]);
  const current = result?.key === key ? result : undefined;

  useEffect(() => {
    // After the first measured preview, prepare edits locally while the user reads.
    // The server binds Apply to the exact settings, transcript and goal snapshot.
    if (!result || result.key === key || !valid || pending) return;
    const timeout = window.setTimeout(() => void preview(), 600);
    return () => window.clearTimeout(timeout);
  });

  useEffect(() => () => request.current?.abort(), []);

  const preview = async () => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setPending(true);
    setError('');
    const start = performance.now();
    try {
      const data = await sessionRequest<Preview>(chatId, '/context/preview', 'POST', body, controller.signal);
      if (!controller.signal.aborted) {
        setResult({ key, data, elapsed: Math.round(performance.now() - start) });
      }
    } catch (failure) {
      if (!controller.signal.aborted) {
        setError(failure instanceof Error ? failure.message : 'Could not preview the history.');
        setResult(undefined);
      }
    } finally {
      if (!controller.signal.aborted) setPending(false);
    }
  };

  return <section className="turn-fields" aria-label="History budget">
    <h3>History budget</h3>
    <p>Preview the history sent with future prompts. Geist extracts short quotes locally and keeps recent
      turns and pending decisions intact. Your transcript stays unchanged. System instructions, memory,
      the new message and generated replies use additional space.</p>
    <p>{policy.budget
      ? 'Active budget · ' + policy.budget.toLocaleString() + ' characters · ' + policy.excluded.length + ' excluded'
      : 'Using the standard history window'}</p>
    <div className="session-grid">
      <label>Character limit
        <input type="number" min={500} max={60000} value={budget} onChange={e => setBudget(e.target.value)} />
      </label>
      <label>Keep recent turns
        <input type="number" min={1} max={8} value={recent} onChange={e => setRecent(e.target.value)} />
      </label>
    </div>
    {!valid && <p role="alert">Choose 500 to 60,000 characters and 1 to 8 recent turns.</p>}
    <details>
      <summary>Exclude turns from this history window ({excluded.length})</summary>
      <div className="turn-fields">
        <p>Geist pauses automatic memory lookup while turns are excluded. Existing memories and the saved transcript stay intact.</p>
        {onEarlier && <button type="button" disabled={loadingEarlier} onClick={onEarlier}>Load earlier turns</button>}
        <div className="session-turns">
          {turns.map((turn, index) => {
            const number = first + index + 1;
            const checked = excluded.includes(number);
            return <label key={number}>
              <input type="checkbox" aria-label={'Exclude turn ' + number} checked={checked}
                disabled={!checked && excluded.length >= 256}
                onChange={() => setExcluded(checked ? excluded.filter(n => n !== number) : [...excluded, number])} />
              {number}. {promptOnly(turn.user).slice(0, 120)}
            </label>;
          })}
        </div>
      </div>
    </details>
    <div className="turn-actions">
      <button type="button" disabled={pending || !valid}
        onClick={() => void preview()}>{pending ? 'Preparing…' : 'Preview compression'}</button>
      {policy.budget && <button type="button" disabled={running}
        onClick={() => {
          if (!policy.excluded.length || window.confirm('Restore standard history and remove all turn exclusions?')) {
            onSave(null);
          }
        }}>Restore standard history</button>}
    </div>
    {error && <p role="alert">{error}</p>}
    {current && <>
      <section className="session-card">
        <h3>Preview · {current.data.used.toLocaleString()} of {body.budget.toLocaleString()} characters</h3>
        <p>{current.data.history_chars.toLocaleString()} eligible characters before compression
          {' · '}prepared in {current.elapsed} ms</p>
        <dl className="session-sources">
          {(Object.keys(labels) as Sources[]).map(source => <div key={source}>
            <dt>{labels[source]}</dt>
            <dd>{current.data.sources[source].toLocaleString()}</dd>
          </div>)}
        </dl>
        <p>Outside this budget · {current.data.base_prompt_chars} base instruction characters
          {' · '}{composerLength} draft characters. Tool instructions and retrieved context vary by turn.</p>
        {!!current.data.retained.length && <p>Kept in full · {current.data.retained.join(', ')}</p>}
        {current.data.summary
          ? <div className="skill-instructions">{current.data.summary}</div>
          : <p>No older excerpts fit or were needed.</p>}
      </section>
      <div className="turn-actions">
        <button type="button" className="button" disabled={running || pending}
          onClick={() => onSave({ ...body, digest: current.data.digest })}>
          Apply history budget
        </button>
        <small>Geist recalculates this window as the conversation grows.</small>
      </div>
    </>}
  </section>;
}
