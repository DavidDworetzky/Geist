import { useEffect, useRef, useState } from 'react';
import type { ChatPair } from '../chatTypes';
import type { MessageMatch } from './ChatMessageSearch';
import { Review, SkillReview, TurnSelection } from './SkillReview';
import SkillCuration from './SkillCuration';
import TurnDialog from './TurnDialog';
import {
  downloadBundle, originLabel, pin, readBundle, SelectedSkill, SkillBundle,
  SkillDetail, SkillDraft, skillRequest, SkillSummary, SkillText,
} from './skillApi';

interface Props {
  chatId: number | null;
  turns: ChatPair[];
  eligible: boolean;
  selection?: SelectedSkill[];
  onEarlier?: () => void;
  loadingEarlier?: boolean;
  onChoose: (skills: SelectedSkill[], fresh: boolean) => void;
  onUnavailable: (id: string) => void;
  onOpenSource: (target: MessageMatch) => void;
  onClose: () => void;
}

type Source = Pick<MessageMatch, 'chat_id' | 'turn_id' | 'turn_index' | 'snippet'>;

const current = (item: SkillSummary): SelectedSkill => ({
  skill_id: item.skill_id, revision: item.current_revision, name: item.name,
});

const errorMessage = (error: unknown) =>
  error instanceof Error ? error.message : 'The skill library is unavailable.';

export default function SkillLibrary({
  chatId, turns, eligible, onChoose, onUnavailable, onOpenSource, onClose,
  selection, onEarlier, loadingEarlier,
}: Props) {
  const [items, setItems] = useState<SkillSummary[]>([]);
  const [query, setQuery] = useState('');
  const [archived, setArchived] = useState(false);
  const [curating, setCurating] = useState(false);
  const [detail, setDetail] = useState<SkillDetail | null>(null);
  const [revision, setRevision] = useState(0);
  const [sources, setSources] = useState<Source[]>([]);
  const [bundle, setBundle] = useState<SelectedSkill[]>(selection ?? []);
  const [review, setReview] = useState<Review | null>(null);
  const [selecting, setSelecting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const fileInput = useRef<HTMLInputElement>(null);
  const alert = useRef<HTMLParagraphElement>(null);
  const preflight = useRef<AbortController | null>(null);

  useEffect(() => {
    if (error) alert.current?.focus();
  }, [error]);

  useEffect(() => {
    const controller = new AbortController();
    skillRequest<SkillSummary[]>('', 'GET', undefined, controller.signal)
      .then(skills => {
        if (controller.signal.aborted) return;
        if (!Array.isArray(skills)) throw new Error('Could not read the skill library.');
        setItems(skills);
      })
      .catch(reason => { if (!controller.signal.aborted) setError(errorMessage(reason)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => {
      controller.abort();
      preflight.current?.abort();
    };
  }, []);

  const perform = async (operation: () => Promise<void>) => {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await operation();
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  };

  const preview = (item: SkillDetail | null) => {
    setDetail(item);
    setRevision(item?.current_revision ?? 0);
    setSources([]);
  };
  const show = (id: string) => perform(async () => {
    preview(await skillRequest<SkillDetail>(id));
  });
  const update = (item: SkillDetail) => {
    setArchived(Boolean(item.archived));
    setItems(all => [item, ...all.filter(row => row.skill_id !== item.skill_id)]);
    setBundle(all => all.map(row => row.skill_id === item.skill_id ? { ...row, name: item.name } : row));
    setQuery('');
    preview(item);
  };
  const revoke = (id: string) => {
    setBundle(all => all.filter(row => row.skill_id !== id));
    onUnavailable(id);
  };
  const back = () => {
    setReview(null);
    setSelecting(false);
    setError('');
    setNotice('');
  };
  const close = () => {
    if (review && !window.confirm('Discard the unsaved instructions and close the skill library?')) return;
    onClose();
  };
  const draft = (turn_ids: string[]) => perform(async () => {
    const result = await skillRequest<SkillDraft>('draft', 'POST', { chat_id: chatId, turn_ids });
    setSelecting(false);
    setReview({ kind: 'chat', draft: result });
  });
  const readFile = (file: File) => perform(async () => {
    if (file.size > 256 * 1024) throw new Error('Choose a JSON file up to 256 KiB.');
    const contents = await file.text();
    setReview({ kind: 'import', items: readBundle(contents).skills });
  });
  const save = (entries: SkillText[]) => perform(async () => {
    if (review?.kind === 'import') {
      const imported = await skillRequest<SkillSummary[]>('import', 'POST', {
        approved: true, bundle: { format: 'geist-skills-v1', skills: entries },
      });
      setItems(all => [...imported, ...all]);
      setArchived(false);
      setQuery('');
      preview(null);
      setBundle(imported.map(current));
      setNotice('Imported skills are ready in the order shown below.');
    } else {
      const editing = review?.kind === 'edit' ? review.skill : null;
      const saved = await skillRequest<SkillDetail>(editing?.skill_id ?? '', editing ? 'PUT' : 'POST', {
        ...entries[0], approved: true,
        ...(editing && { expected_revision: editing.current_revision }),
        ...(review?.kind === 'chat' && { source: review.draft.source }),
      });
      update(saved);
      setNotice('Saved v' + saved.current_revision + '. Test it in a new chat with memory off.');
    }
    setReview(null);
  });
  const toggle = (item: SkillDetail) => perform(async () => {
    const saved = await skillRequest<SkillDetail>(item.skill_id, 'PATCH', { enabled: !item.enabled });
    update(saved);
    if (!saved.enabled) {
      revoke(saved.skill_id);
      setNotice('Disabled for every chat and routine, including older revisions.');
    }
  });
  const remove = (item: SkillDetail) => {
    if (!window.confirm('Delete “' + item.name + '” and every revision? Routines pinned to it will stop working. This cannot be undone.')) return;
    void perform(async () => {
      await skillRequest<void>(item.skill_id, 'DELETE');
      setItems(all => all.filter(row => row.skill_id !== item.skill_id));
      revoke(item.skill_id);
      preview(null);
      setNotice('Skill deleted.');
    });
  };
  const restore = (item: SkillDetail) => {
    if (!window.confirm('Restore the instructions from v' + revision + ' as a new revision? Pinned routines stay unchanged.')) return;
    void perform(async () => {
      update(await skillRequest<SkillDetail>(item.skill_id + '/rollback', 'POST', {
        approved: true, expected_revision: item.current_revision, revision,
      }));
      setNotice('Instructions restored as a new revision.');
    });
  };
  const exportFile = (rows: SelectedSkill[]) => perform(async () => {
    const file = await skillRequest<SkillBundle>('export', 'POST', { skills: rows.map(pin) });
    downloadBundle(file);
  });
  const choose = (rows: SelectedSkill[], fresh: boolean) => perform(async () => {
    const controller = new AbortController();
    preflight.current?.abort();
    preflight.current = controller;
    await skillRequest<void>('preflight', 'POST', { skills: rows.map(pin) }, controller.signal);
    if (!controller.signal.aborted) onChoose(rows, fresh);
  });
  const source = (item: SkillDetail, index?: number) => perform(async () => {
    setSources([]);
    const path = item.skill_id + '/revisions/' + revision + '/source';
    const live = await skillRequest<Source[]>(path);
    if (index === undefined && live.length > 1) {
      setSources(live);
    } else {
      const match = live[index ?? 0];
      if (!match) throw new Error('Source unavailable.');
      onOpenSource({ ...match, role: 'user', title: '' });
    }
  });

  const retention = (item: SkillDetail, action: 'pin' | 'unpin' | 'archive' | 'restore') => {
    if (action === 'archive' && !window.confirm('Archive “' + item.name + '”? All approved revisions will be kept. Pending proposals will be cleared.')) return;
    void perform(async () => {
      const saved = await skillRequest<SkillDetail>(item.skill_id + '/curation/retention', 'POST', {
        action, expected_revision: item.current_revision,
      });
      update(saved);
      if (saved.archived) revoke(saved.skill_id);
    });
  };
  const archivedCount = items.filter(item => item.archived).length;
  const visible = items.filter(item => Boolean(item.archived) === archived &&
    (item.name + ' ' + originLabel[item.origin]).toLowerCase().includes(query.trim().toLowerCase()))
    .sort((a, b) => Number(Boolean(b.pinned)) - Number(Boolean(a.pinned)));
  const selected = detail?.revisions.find(item => item.revision === revision);
  const choice = detail && selected ? { ...current(detail), revision } : null;
  const inBundle = bundle.find(item => item.skill_id === choice?.skill_id);
  const canDraft = eligible && chatId !== null && (onEarlier !== undefined || turns.some(turn =>
    (turn.turn_id || turn.run_id) && turn.user && (!turn.status || turn.status === 'completed')));

  return <TurnDialog title="Skill library" wide busy={busy} onClose={close}>
    {error && <p role="alert" tabIndex={-1} ref={alert}>{error}</p>}
    {loading && <p role="status">Loading skills…</p>}
    {busy && <p role="status">Working…</p>}
    {!busy && notice && !review && !selecting && <p role="status">{notice}</p>}
    <fieldset className="turn-fields" disabled={loading || busy}>
      {curating ? <SkillCuration items={items} initial={detail} perform={perform}
        onChange={saved => { update(saved); if (saved.archived) revoke(saved.skill_id); }}
        onBack={() => { setCurating(false); back(); }} />
        : selecting ? <TurnSelection turns={turns} onDraft={draft} onDiscard={back}
        onEarlier={onEarlier} loadingEarlier={loadingEarlier} />
        : review ? <SkillReview review={review} onSave={save} onDiscard={back} />
        : <>
          <div className="turn-actions">
            <button type="button" className="button" onClick={() => { back(); setReview({ kind: 'manual' }); }}>New skill</button>
            <button type="button" disabled={!canDraft} onClick={() => { back(); setSelecting(true); }}>Draft from chat</button>
            <button type="button" onClick={() => fileInput.current?.click()}>Import JSON</button>
            <button type="button" onClick={() => { back(); setCurating(true); }}>Review skills</button>
            <input hidden ref={fileInput} type="file" aria-label="Import a skill file" accept=".json,application/json"
              onChange={event => {
                const file = event.target.files?.[0];
                event.target.value = '';
                if (file) void readFile(file);
              }} />
          </div>
          {!canDraft && <p>To draft from chat, open a completed public chat with memory on. Private, folder and local-only chats stay separate.</p>}
          <div className="skill-browser">
            <div className="turn-fields">
              <input type="search" placeholder="Search skills" aria-label="Search skills"
                value={query} onChange={event => { setQuery(event.target.value); preview(null); }} />
              {(archived || archivedCount > 0) && <button type="button"
                onClick={() => { setArchived(!archived); setQuery(''); preview(null); }}>
                {archived ? 'Back to active skills' : 'Archived (' + archivedCount + ')'}
              </button>}
              <div className="skill-list">
                {visible.map(item => <button key={item.skill_id} type="button"
                  aria-pressed={detail?.skill_id === item.skill_id} onClick={() => void show(item.skill_id)}>
                  <strong>{item.name}</strong>
                  <small>{originLabel[item.origin]} · v{item.current_revision}
                    {item.pinned && ' · Pinned'}{item.archived ? ' · Archived' : !item.enabled && ' · Disabled'}</small>
                </button>)}
                {!loading && !busy && !visible.length && <p>{items.length ? 'No matching skills.' : 'No saved skills yet.'}</p>}
              </div>
            </div>
            {detail && selected && choice ? <section className="turn-fields">
              <h3>{detail.name}</h3>
              <small>{originLabel[detail.origin]} · {detail.archived ? 'Archived' : detail.enabled ? 'Enabled' : 'Disabled'} · Current v{detail.current_revision}</small>
              {detail.pinned && <small>Pinned skills stay at the top. Unpin before archiving or deleting.</small>}
              <label>Preview revision
                <select value={revision} onChange={event => { setRevision(Number(event.target.value)); setSources([]); }}>
                  {detail.revisions.map(item => <option key={item.revision} value={item.revision}>
                    v{item.revision} · {originLabel[item.origin]}{item.restored_from && ' from v' + item.restored_from} · {new Date(item.created_at).toLocaleString()}
                  </option>)}
                </select>
              </label>
              <div className="skill-instructions">{selected.instructions}</div>
              {selected.has_source && <button type="button" onClick={() => void source(detail)}>Open source chat</button>}
              {sources.map((match, index) => <button key={match.turn_index} type="button" onClick={() => void source(detail, index)}>
                Turn {match.turn_index + 1} · {match.snippet || 'Open request'}
              </button>)}
              {detail.enabled && <div className="turn-actions">
                <button type="button" className="button" onClick={() => void choose([choice], false)}>Use for next message</button>
                <button type="button" onClick={() => void choose([choice], true)}>Test in a new chat</button>
                <button type="button" disabled={inBundle ? inBundle.revision === revision : bundle.length >= 8}
                  onClick={() => setBundle(inBundle
                    ? bundle.map(item => item === inBundle ? choice : item)
                    : [...bundle, choice])}>
                  {!inBundle ? 'Add to bundle' : inBundle.revision === revision ? 'In bundle' : 'Use v' + revision + ' in bundle'}
                </button>
              </div>}
              <div className="turn-actions">
                {detail.archived ? <button type="button" onClick={() => retention(detail, 'restore')}>Restore to library</button> : <>
                {revision === detail.current_revision
                  ? <button type="button" onClick={() => { back(); setReview({ kind: 'edit', skill: detail }); }}>Edit or rename</button>
                  : <button type="button" onClick={() => restore(detail)}>Restore v{revision}</button>}
                <button type="button" onClick={() => void toggle(detail)}>{detail.enabled ? 'Disable' : 'Enable'}</button>
                <button type="button" onClick={() => retention(detail, detail.pinned ? 'unpin' : 'pin')}>
                  {detail.pinned ? 'Unpin skill' : 'Pin skill'}
                </button>
                {detail.enabled && revision === detail.current_revision && <button type="button"
                  onClick={() => { back(); setCurating(true); }}>Review or correct</button>}
                <button type="button" disabled={detail.pinned} onClick={() => retention(detail, 'archive')}>Archive skill</button>
                </>}
                <button type="button" onClick={() => void exportFile([choice])}>Export JSON</button>
                <button type="button" disabled={detail.pinned} className="turn-danger" onClick={() => remove(detail)}>Delete</button>
              </div>
            </section> : <div className="skill-welcome">
              <h3>{items.length ? 'Choose a skill to preview' : 'Save a procedure you use often'}</h3>
              <p>Review instructions before saving. Select a revision for your next message or combine up to eight skills in order.</p>
              <p>Testing opens a fresh chat with memory off. You can pin a revision in the routine editor.</p>
            </div>}
          </div>
          {bundle.length > 0 && <section className="turn-fields skill-bundle">
            <h3>Ordered bundle · {bundle.length} of 8</h3>
            <p>Combine up to 24,000 characters of instructions. Exported JSON contains only names and instructions.</p>
            {bundle.map((item, index) => <div key={item.skill_id} className="turn-actions">
              <strong>{index + 1}. {item.name} · v{item.revision}</strong>
              <button type="button" aria-label={'Move ' + item.name + ' up'} disabled={index === 0}
                onClick={() => setBundle(move(bundle, index, -1))}>↑</button>
              <button type="button" aria-label={'Move ' + item.name + ' down'} disabled={index === bundle.length - 1}
                onClick={() => setBundle(move(bundle, index, 1))}>↓</button>
              <button type="button" aria-label={'Remove ' + item.name + ' from bundle'}
                onClick={() => setBundle(bundle.filter(row => row !== item))}>Remove</button>
            </div>)}
            <div className="turn-actions">
              <button type="button" className="button" onClick={() => void choose(bundle, false)}>Use bundle</button>
              <button type="button" onClick={() => void choose(bundle, true)}>Test bundle in a new chat</button>
              <button type="button" onClick={() => void exportFile(bundle)}>Export bundle</button>
            </div>
          </section>}
        </>}
    </fieldset>
  </TurnDialog>;
}

function move(items: SelectedSkill[], index: number, offset: number) {
  const next = [...items];
  next.splice(index + offset, 0, ...next.splice(index, 1));
  return next;
}
