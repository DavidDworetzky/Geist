import { useEffect, useState } from 'react';
import { SkillDetail, skillRequest, SkillSummary } from './skillApi';
import './SkillCuration.css';

interface Overview {
  enabled: boolean;
  last_review_at: string | null;
  pending: string[];
}

interface Proposal {
  proposal_id: string;
  base_revision: number;
  action: 'archive' | 'revise';
  reason: string;
  diff: string;
}

interface ReviewState {
  use_count: number;
  last_used_at: string | null;
  scheduled_revisions: number[];
  proposal: Proposal | null;
}

interface Props {
  items: SkillSummary[];
  initial: SkillDetail | null;
  perform: (operation: () => Promise<void>) => Promise<void>;
  onBack: () => void;
  onChange: (skill: SkillDetail) => void;
}

function Diff({ proposal }: { proposal: Proposal }) {
  return <div className="turn-fields">
    <h4>{proposal.action === 'archive' ? 'Proposed archive' : 'Proposed revision'}</h4>
    <p>{proposal.reason}</p>
    <pre className="skill-instructions skill-diff" aria-label="Proposed changes" dir="auto">
      {proposal.diff.split('\n').map((line, index) => <span key={index}
        className={line.startsWith('+') ? 'skill-added' : line.startsWith('-') ? 'skill-removed' : ''}>
        {line + '\n'}
      </span>)}
    </pre>
    <small>Existing revisions and scheduled pins stay unchanged.</small>
  </div>;
}

export default function SkillCuration({ items, initial, perform, onBack, onChange }: Props) {
  const [overview, setOverview] = useState<Overview | null>(null);
  const [key, setKey] = useState(initial && !initial.archived ? initial.skill_id : '');
  const [review, setReview] = useState<{ item: SkillDetail; state: ReviewState } | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [correction, setCorrection] = useState('');
  const [replacing, setReplacing] = useState('');
  const [reload, setReload] = useState(0);
  const entry = items.find(item => item.skill_id === key && !item.archived);
  const visible = items.filter(item => !item.archived);
  const selected = entry && review?.item.skill_id === entry.skill_id ? review : null;
  const proposal = selected?.state.proposal;
  const pending = overview?.pending ?? [];
  const prefix = key + '/curation';

  useEffect(() => {
    const controller = new AbortController();
    skillRequest<Overview>('curation', 'GET', undefined, controller.signal).then(result => {
      if (!controller.signal.aborted) {
        setOverview(result);
        setKey(previous => previous || result.pending[0] || '');
      }
    }).catch(() => {
      if (!controller.signal.aborted) setError('Local review settings are unavailable.');
    });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    setReview(null);
    if (!entry || !overview?.enabled) return;
    const controller = new AbortController();
    const { signal } = controller;
    Promise.all([
      skillRequest<SkillDetail>(entry.skill_id, 'GET', undefined, signal),
      skillRequest<ReviewState>(entry.skill_id + '/curation', 'GET', undefined, signal),
    ]).then(([item, state]) => {
      if (!signal.aborted) setReview({ item, state });
    }).catch(() => {
      if (!signal.aborted) setError('Refresh the library to review this skill.');
    });
    return () => controller.abort();
  }, [entry, overview?.enabled, reload]);

  function reset() {
    setCorrection('');
    setReplacing('');
    setError('');
    setNotice('');
  }

  function configure(enabled: boolean) {
    if (!enabled && !window.confirm('Turn off local review and remove usage counts and pending proposals? Saved revisions and pins will stay.')) return;
    void perform(async () => {
      const next = await skillRequest<Overview>('curation', 'PUT', { enabled });
      reset();
      setOverview(next);
    });
  }

  function inspect() {
    void perform(async () => {
      setOverview(await skillRequest<Overview>('curation/review', 'POST'));
      setReload(value => value + 1);
      setNotice('Reviewed up to 12 skills locally.');
    });
  }

  function propose() {
    if (!selected) return;
    void perform(async () => {
      const draft = await skillRequest<Proposal>(prefix + '/correction', 'POST', {
        expected_revision: selected.item.current_revision,
        correction: correction.trim(),
        ...(replacing.trim() && { replacing }),
      });
      reset();
      setReview({ ...selected, state: { ...selected.state, proposal: draft } });
      setOverview(previous => previous && ({ ...previous, pending: [key, ...previous.pending.filter(id => id !== key)] }));
    });
  }

  function decide(decision: 'accept' | 'reject') {
    if (!proposal) return;
    void perform(async () => {
      const item = await skillRequest<SkillDetail>(prefix + '/decision', 'POST', {
        expected_revision: proposal.base_revision,
        proposal_id: proposal.proposal_id,
        decision,
      });
      setReview(null);
      onChange(item);
      if (item.archived) setKey('');
      setOverview(previous => previous && ({ ...previous, pending: previous.pending.filter(id => id !== key) }));
      setNotice(decision === 'reject' ? 'Proposal rejected. No saved revision changed.'
        : item.archived ? 'Skill archived. All revisions are available to restore.'
        : 'Saved v' + item.current_revision + '. Existing routine pins are unchanged.');
    });
  }

  return <div className="turn-fields skill-curation">
    <div className="turn-actions">
      <button type="button" onClick={onBack}>Back to library</button>
      <h3>Local skill review</h3>
    </div>
    <p>Count completed uses in public chats and routines with memory on. Private, local-only and vision turns are skipped.
      Idle reviews use only approved instructions, counts and dates. Every proposed change needs your approval.</p>
    {error && <p role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
    {overview && <div className="turn-actions">
      <button type="button" className={overview.enabled ? '' : 'button'} onClick={() => configure(!overview.enabled)}>
        {overview.enabled ? 'Turn off and clear review data' : 'Enable local review'}
      </button>
      {overview.enabled && <>
        <button type="button" onClick={inspect}>Review now</button>
        <small>{pending.length} pending{overview.last_review_at && ' · Last pass ' + new Date(overview.last_review_at).toLocaleString()}</small>
      </>}
    </div>}
    {overview?.enabled && <div className="skill-browser">
      <div className="skill-list">
        {visible.length === 0 && <p>No active skills to review.</p>}
        {visible.sort((a, b) => Number(pending.includes(b.skill_id)) - Number(pending.includes(a.skill_id)))
          .map(row => <button type="button" key={row.skill_id} aria-pressed={key === row.skill_id}
            onClick={() => { if (key !== row.skill_id) { reset(); setKey(row.skill_id); } }}>
            <strong>{row.name}</strong>
            <small>v{row.current_revision}{row.pinned && ' · Pinned'}{pending.includes(row.skill_id) && ' · Pending review'}</small>
          </button>)}
      </div>
      {selected ? <section className="turn-fields">
        <h3>{selected.item.name} · v{selected.item.current_revision}</h3>
        <small>
          {selected.state.use_count} completed uses
          {selected.state.last_used_at && ' · Last used ' + new Date(selected.state.last_used_at).toLocaleDateString()}
        </small>
        {selected.state.scheduled_revisions.length > 0 && <p>
          Scheduled versions · {selected.state.scheduled_revisions.map(version => 'v' + version).join(', ')}
        </p>}
        <div className="skill-instructions" dir="auto">{selected.item.revisions[0].instructions}</div>
        {proposal ? <>
          <Diff proposal={proposal} />
          <div className="turn-actions">
            <button type="button" className="button" onClick={() => decide('accept')}
              disabled={!selected.item.enabled || proposal.base_revision !== selected.item.current_revision
                || (proposal.action === 'archive' && (selected.item.pinned || selected.state.scheduled_revisions.length > 0))}>
              {proposal.action === 'archive' ? 'Approve archive' : 'Approve new revision'}
            </button>
            <button type="button" onClick={() => decide('reject')}>Reject proposal</button>
          </div>
        </> : selected.item.enabled ? <>
          <label>Existing passage to replace (optional)
            <textarea rows={2} maxLength={2000} value={replacing} placeholder="Leave blank to add an instruction"
              onChange={event => setReplacing(event.target.value)} />
          </label>
          <label>Correction
            <textarea rows={3} maxLength={2000} value={correction} placeholder="State the instruction you want to keep"
              onChange={event => setCorrection(event.target.value)} />
          </label>
          <small>Leave out chat transcripts, tool output and sensitive values.</small>
          <div className="turn-actions">
            <button type="button" disabled={!correction.trim()} onClick={propose}>Propose correction</button>
          </div>
        </> : <p>Enable this skill in the library to propose a correction.</p>}
      </section> : <p>{entry ? 'Loading review…' : 'Choose a skill to review its use or suggest a correction.'}</p>}
    </div>}
  </div>;
}
