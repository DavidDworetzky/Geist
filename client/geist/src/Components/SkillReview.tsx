import { useState } from 'react';
import type { ChatPair } from '../chatTypes';
import type { SkillDetail, SkillDraft, SkillText } from './skillApi';

export type Review =
  | { kind: 'manual' }
  | { kind: 'chat'; draft: SkillDraft }
  | { kind: 'edit'; skill: SkillDetail }
  | { kind: 'import'; items: SkillText[] };

function originals(review: Review): SkillText[] {
  if (review.kind === 'import') return review.items;
  if (review.kind === 'edit') {
    return [{ name: review.skill.name, instructions: review.skill.revisions[0].instructions }];
  }
  return [{ name: '', instructions: review.kind === 'chat' ? review.draft.instructions : '' }];
}

interface ReviewProps {
  review: Review;
  onSave: (items: SkillText[]) => void;
  onDiscard: () => void;
}

export function SkillReview({ review, onSave, onDiscard }: ReviewProps) {
  const original = originals(review);
  const [items, setItems] = useState(original);
  const total = items.reduce((sum, item) => sum + item.instructions.length, 0);
  const valid = total <= 24000 && items.every(item => item.name.trim() && item.instructions.trim())
    && (review.kind !== 'edit' || items[0].name.trim() !== original[0].name
      || items[0].instructions.trim() !== original[0].instructions);
  const importing = review.kind === 'import';
  const modify = (index: number, change: Partial<SkillText>) =>
    setItems(current => current.map((item, i) => i === index ? { ...item, ...change } : item));

  return <div className="turn-fields">
    <h3>{importing ? 'Review imported instructions'
      : review.kind === 'edit' ? 'Review changes to v' + review.skill.current_revision
        : 'Review a new skill'}</h3>
    <p>Remove personal details and sensitive values. When invoked, these instructions go to the selected model.</p>
    {importing && <p>Check each entry before importing. Trust only instructions you understand. All entries will be saved as new skills in the order shown.</p>}
    {review.kind === 'edit' && <p>Saving creates a revision. Existing routines will keep their pinned versions.</p>}
    {review.kind === 'chat' && <>
      <p>This draft uses your selected requests and corrections. Remove one-time details and make the procedure reusable.</p>
      {review.draft.omitted > 0 && <p role="status">Some messages were too long or appeared to contain sensitive information. We left them out.</p>}
      <p>Deleting or restricting the source chat removes its link. The saved instructions stay in your library.</p>
    </>}
    {items.map((item, index) => {
      const previous = original[index];
      const changed = previous.instructions !== item.instructions || previous.name !== item.name;
      return <div key={index} className="turn-fields skill-review-entry">
        {items.length > 1 && <strong>Skill {index + 1} of {items.length}</strong>}
        <label>Skill name
          <input maxLength={80} required value={item.name} placeholder="Weekly project report"
            onChange={event => modify(index, { name: event.target.value })} />
        </label>
        <label>Instructions
          <textarea required value={item.instructions} maxLength={12000} rows={items.length === 1 ? 8 : 4}
            placeholder="Describe the steps, corrections and expected result."
            onChange={event => modify(index, { instructions: event.target.value })} />
        </label>
        <small>{item.instructions.length.toLocaleString()} / 12,000 characters</small>
        {changed && previous.instructions && <details>
          <summary>Compare with original</summary>
          {previous.name && <strong>{previous.name}</strong>}
          <div className="skill-instructions">{previous.instructions}</div>
        </details>}
      </div>;
    })}
    {total > 24000 && <p role="alert">Reduce the combined instructions to 24,000 characters.</p>}
    <div className="turn-actions">
      <button type="button" onClick={onDiscard}>{importing ? 'Cancel import' : 'Discard draft'}</button>
      <button type="button" className="button" disabled={!valid} onClick={() => onSave(items)}>
        {importing ? 'Approve import' : 'Approve and save'}
      </button>
    </div>
  </div>;
}

export function TurnSelection({ turns, onDraft, onDiscard, onEarlier, loadingEarlier }: {
  turns: ChatPair[];
  onDraft: (ids: string[]) => void;
  onDiscard: () => void;
  onEarlier?: () => void;
  loadingEarlier?: boolean;
}) {
  const [ids, setIds] = useState<string[]>([]);
  return <div className="turn-fields">
    <h3>Choose turns from this chat</h3>
    <p>Select up to 12 requests or corrections. Only your text is drafted, in chat order. Replies, files and tools stay out.</p>
    {onEarlier && <button type="button" onClick={onEarlier} disabled={loadingEarlier}>
      {loadingEarlier ? 'Loading earlier turns…' : 'Load earlier turns'}
    </button>}
    <div className="skill-turn-list">
      {turns.map(turn => {
        const id = turn.turn_id || turn.run_id;
        if (!id || !turn.user || (turn.status && turn.status !== 'completed')) return null;
        const checked = ids.includes(id);
        const text = turn.user.trim().startsWith('--- File:')
          ? turn.user.split('\n\nUser Query: ').slice(1).join('') : turn.user;
        return <label key={id}>
          <input type="checkbox" checked={checked} disabled={!checked && ids.length >= 12}
            onChange={() => setIds(checked ? ids.filter(item => item !== id) : [...ids, id])} />
          <span>{text.slice(0, 240) || 'Request with an attachment'}{text.length > 240 && '…'}
            {turn.instructions?.filter(item => item.status === 'applied').map(item =>
              <small key={item.id}>Correction · {item.text.slice(0, 160)}</small>)}
          </span>
        </label>;
      })}
    </div>
    <div className="turn-actions">
      <button type="button" onClick={onDiscard}>Back</button>
      <button type="button" className="button" disabled={!ids.length} onClick={() => onDraft(ids)}>
        Draft from selected turns ({ids.length})
      </button>
    </div>
  </div>;
}
