import { useEffect, useId, useState } from 'react';
import type { SkillPin } from '../chatTypes';
import { SkillDetail, skillRequest, SkillSummary } from './skillApi';

export type { SkillPin } from '../chatTypes';

interface Props {
  value: SkillPin | null;
  onChange: (pin: SkillPin | null) => void;
  disabled?: boolean;
}

export default function SkillPicker({ value, onChange, disabled }: Props) {
  const id = useId();
  const [skills, setSkills] = useState<SkillSummary[] | null>(null);
  const [detail, setDetail] = useState<SkillDetail | null>(null);
  const [failed, setFailed] = useState(false);
  const [update, setUpdate] = useState(0);
  const selected = value && skills?.find(item => item.skill_id === value.skill_id);

  useEffect(() => {
    const controller = new AbortController();
    setFailed(false);
    skillRequest<SkillSummary[]>('', 'GET', undefined, controller.signal).then(items => {
      if (controller.signal.aborted) return;
      if (!Array.isArray(items) || items.some(item => !item?.skill_id)) {
        setFailed(true);
        return;
      }
      setSkills(items);
    }).catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [update]);

  useEffect(() => {
    const controller = new AbortController();
    setDetail(null);
    if (selected?.enabled) {
      setFailed(false);
      skillRequest<SkillDetail>(selected.skill_id, 'GET', undefined, controller.signal).then(item => {
        if (controller.signal.aborted) return;
        if (item?.skill_id !== selected.skill_id || !Array.isArray(item.revisions)) {
          setFailed(true);
          return;
        }
        setDetail(item);
      }).catch(() => { if (!controller.signal.aborted) setFailed(true); });
    }
    return () => controller.abort();
  }, [selected]);

  const available = selected && detail && detail.skill_id === selected.skill_id && detail.enabled ? detail : null;
  const revision = available?.revisions.find(item => item.revision === value?.revision);
  return <div className="settings-field">
    <label htmlFor={id} className="settings-label">Skill (optional)</label>
    <select id={id} className="form-control" disabled={disabled}
      value={value?.skill_id ?? ''}
      onChange={event => {
        const item = skills?.find(skill => skill.skill_id === event.target.value && skill.enabled);
        onChange(item ? { skill_id: item.skill_id, revision: item.current_revision } : null);
      }}>
      <option value="">No skill</option>
      {value && !selected && <option disabled value={value.skill_id}>
        {skills ? 'Unavailable skill' : 'Saved skill'} · v{value.revision}
      </option>}
      {skills?.map(item => <option key={item.skill_id} value={item.skill_id} disabled={!item.enabled}>
        {item.name}{item.enabled ? '' : ' (disabled)'}
      </option>)}
    </select>
    {value && available && <>
      <label htmlFor={id + '-revision'} className="settings-label">Pinned revision</label>
      <select id={id + '-revision'} className="form-control" disabled={disabled}
        value={value.revision} onChange={event => onChange({ ...value, revision: Number(event.target.value) })}>
        {!revision && <option disabled value={value.revision}>v{value.revision} (unavailable)</option>}
        {available.revisions.map(item => <option key={item.revision} value={item.revision}>
          v{item.revision}{item.revision === available.current_revision ? ' (current)' : ''}
        </option>)}
      </select>
      {revision && <>
        <span className="settings-description">This routine keeps v{revision.revision} until you choose a different revision.</span>
        <details>
          <summary>Review instructions</summary>
          <p style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{revision.instructions}</p>
        </details>
      </>}
    </>}
    {value && skills && (!selected?.enabled || detail?.enabled === false || (available && !revision)) &&
      <span role="alert">This skill is unavailable. The routine cannot run with this selection.</span>}
    {failed && <span role="alert">
      Could not load skills.{' '}
      <button type="button" className="button button-secondary button-small"
        onClick={() => setUpdate(current => current + 1)}>Retry</button>
    </span>}
  </div>;
}
