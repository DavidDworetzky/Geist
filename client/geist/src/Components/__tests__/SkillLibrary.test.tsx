import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import SkillLibrary from '../SkillLibrary';
import SkillPicker from '../SkillPicker';
import { readBundle, SkillDetail } from '../skillApi';

const base = '/api/v1/skills/';
const created_at = '2026-01-01T00:00:00Z';
const detail: SkillDetail = {
  skill_id: 'a'.repeat(32), name: 'Weekly notes', enabled: true, current_revision: 2, origin: 'chat', created_at,
  revisions: [
    { revision: 2, instructions: 'Lead with risks.', origin: 'edit', restored_from: null, has_source: false, created_at },
    { revision: 1, instructions: 'Lead with dates.', origin: 'chat', restored_from: null, has_source: true, created_at },
  ],
};
const other = { ...detail, skill_id: 'b'.repeat(32), name: 'Follow up', enabled: false };
const originalFetch = global.fetch;
const response = (result: unknown, status = 200) => ({
  ok: status < 400, status, json: async () => result,
});
const click = (name: string | RegExp) => fireEvent.click(screen.getByRole('button', { name }));
const file = (contents: unknown) => {
  const json = JSON.stringify(contents);
  const contentsFile = new File([json], 'skills.json', { type: 'application/json' });
  contentsFile.text = async () => json;
  fireEvent.change(screen.getByLabelText('Import a skill file'), { target: { files: [contentsFile] } });
};

async function open() {
  const props = {
    onChoose: jest.fn(), onOpenSource: jest.fn(), onUnavailable: jest.fn(), onClose: jest.fn(),
    chatId: 3, turns: [{ turn_id: 'first', user: 'Start', ai: 'Done' }], eligible: false,
  };
  render(<SkillLibrary {...props} />);
  await screen.findByRole('button', { name: /Weekly notes/ });
  return props;
}

afterEach(() => {
  global.fetch = originalFetch;
  jest.restoreAllMocks();
});

it('browses by name and origin, discards changes, and rechecks a link before opening it', async () => {
  const match = { turn_id: 'selected', turn_index: 1, snippet: 'Use this', chat_id: 3 };
  const request = jest.fn()
    .mockResolvedValueOnce(response([detail, other]))
    .mockResolvedValueOnce(response(detail))
    .mockResolvedValueOnce(response([match, { ...match, turn_index: 2 }]))
    .mockResolvedValueOnce(response({ detail: 'Source is no longer accessible.' }, 404));
  global.fetch = request;
  const props = await open();
  expect(screen.getByRole('button', { name: 'Draft from chat' })).toBeDisabled();
  fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'weekly' } });
  expect(screen.queryByRole('button', { name: /Follow up/ })).not.toBeInTheDocument();
  click(/Weekly notes/);
  await screen.findByText('Lead with risks.');
  click('Edit or rename');
  fireEvent.change(screen.getByLabelText('Instructions'), { target: { value: 'Unsaved edit' } });
  click('Discard draft');
  expect(request).toHaveBeenCalledTimes(2);
  expect(screen.getByText('Lead with risks.')).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Preview revision'), { target: { value: '1' } });
  expect(screen.getByText('Lead with dates.')).toBeInTheDocument();
  click('Open source chat');
  fireEvent.click(await screen.findByRole('button', { name: /Turn 2/ }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Source is no longer accessible.');
  expect(props.onOpenSource).not.toHaveBeenCalled();
  expect(request.mock.calls.slice(-2).map(([url]) => url)).toEqual(
    Array(2).fill(base + detail.skill_id + '/revisions/1/source'),
  );
});

it('requires explicit rollback and removes a disabled revision from both selections', async () => {
  const restored: SkillDetail = {
    ...detail, current_revision: 3, revisions: [
      { ...detail.revisions[1], revision: 3, origin: 'rollback', has_source: false, restored_from: 1 },
      ...detail.revisions,
    ],
  };
  const request = jest.fn()
    .mockResolvedValueOnce(response([detail]))
    .mockResolvedValueOnce(response(detail))
    .mockResolvedValueOnce(response(restored))
    .mockResolvedValueOnce(response({ ...restored, enabled: false }));
  global.fetch = request;
  jest.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
  const props = await open();
  click(/Weekly notes/);
  fireEvent.change(await screen.findByLabelText('Preview revision'), { target: { value: '1' } });
  click('Restore v1');
  expect(request).toHaveBeenCalledTimes(2);
  click('Restore v1');
  expect(await screen.findByText('Instructions restored as a new revision.')).toBeInTheDocument();
  expect(JSON.parse(request.mock.calls[2][1].body)).toEqual({ approved: true, expected_revision: 2, revision: 1 });
  click('Add to bundle');
  expect(screen.getByRole('button', { name: 'Use bundle' })).toBeEnabled();
  click('Disable');
  await screen.findByRole('button', { name: 'Enable' });
  expect(props.onUnavailable).toHaveBeenCalledWith(detail.skill_id);
  expect(screen.queryByRole('button', { name: 'Use bundle' })).not.toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Use for next message' })).not.toBeInTheDocument();
});

it('rejects extra file capabilities, reviews edits before import, then invokes pins in bundle order', async () => {
  const imported = [{ ...detail, current_revision: 1 }, { ...other, current_revision: 1, enabled: true }];
  const request = jest.fn()
    .mockResolvedValueOnce(response([detail]))
    .mockResolvedValueOnce(response(imported))
    .mockResolvedValueOnce(response(null, 204));
  global.fetch = request;
  const props = await open();
  const skills = [
    { name: 'Notes', instructions: 'Draft notes.' },
    { name: 'Follow up', instructions: 'List next actions.' },
  ];
  file({ format: 'geist-skills-v1', skills: [{ ...skills[0], command: 'ignored' }] });
  expect(await screen.findByRole('alert')).toHaveTextContent('only a name and instructions');
  expect(() => readBundle('not json')).toThrow('valid JSON');
  file({ format: 'geist-skills-v1', skills });
  await screen.findByText('Review imported instructions');
  fireEvent.change(screen.getAllByLabelText('Skill name')[0], { target: { value: 'Weekly notes' } });
  expect(request).toHaveBeenCalledTimes(1);
  click('Approve import');
  await screen.findByText('Ordered bundle · 2 of 8');
  expect(JSON.parse(request.mock.calls[1][1].body)).toEqual({
    approved: true, bundle: { format: 'geist-skills-v1', skills: [{ ...skills[0], name: 'Weekly notes' }, skills[1]] },
  });
  click('Move Follow up up');
  click('Use bundle');
  await waitFor(() => expect(props.onChoose).toHaveBeenCalledWith([
    { skill_id: other.skill_id, name: other.name, revision: 1 },
    { skill_id: detail.skill_id, name: detail.name, revision: 1 },
  ], false));
  expect(request).toHaveBeenLastCalledWith(base + 'preflight', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ skills: [
      { skill_id: other.skill_id, revision: 1 }, { skill_id: detail.skill_id, revision: 1 },
    ] }),
  }));
});

it('keeps an oversized or revoked bundle open to repair before changing chats', async () => {
  const second = { ...other, enabled: true };
  const request = jest.fn()
    .mockResolvedValueOnce(response([detail, second]))
    .mockResolvedValueOnce(response(detail))
    .mockResolvedValueOnce(response(second))
    .mockResolvedValueOnce(response({ detail: 'Select fewer skills to stay under 24,000 characters.' }, 422))
    .mockResolvedValueOnce(response({ detail: 'This skill was disabled.' }, 404))
    .mockResolvedValueOnce(response(null, 204));
  global.fetch = request;
  const props = await open();
  click(/Weekly notes/);
  await screen.findByText('Lead with risks.');
  click('Add to bundle');
  click(/Follow up/);
  await screen.findByRole('heading', { name: 'Follow up' });
  click('Add to bundle');
  click('Test bundle in a new chat');
  expect(await screen.findByRole('alert')).toHaveTextContent('24,000');
  expect(props.onChoose).not.toHaveBeenCalled();
  expect(screen.getByText('Ordered bundle · 2 of 8')).toBeInTheDocument();
  click('Use bundle');
  expect(await screen.findByRole('alert')).toHaveTextContent('disabled');
  expect(props.onChoose).not.toHaveBeenCalled();
  click('Remove Follow up from bundle');
  click('Test bundle in a new chat');
  await waitFor(() => expect(props.onChoose).toHaveBeenCalledWith([
    { skill_id: detail.skill_id, name: detail.name, revision: 2 },
  ], true));
});

it('preserves a draft when the user declines to close the review', async () => {
  global.fetch = jest.fn().mockResolvedValueOnce(response([detail]));
  jest.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
  const props = await open();
  click('New skill');
  fireEvent.change(screen.getByLabelText('Instructions'), { target: { value: 'Unsaved instructions' } });
  click('Close Skill library');
  expect(props.onClose).not.toHaveBeenCalled();
  expect(screen.getByLabelText('Instructions')).toHaveValue('Unsaved instructions');
  click('Close Skill library');
  expect(props.onClose).toHaveBeenCalledTimes(1);
});

it('retains the original revision of an edited routine until a user explicitly picks another', async () => {
  const change = jest.fn();
  global.fetch = jest.fn().mockResolvedValueOnce(response([detail, other])).mockResolvedValueOnce(response(detail));
  render(<SkillPicker value={{ skill_id: detail.skill_id, revision: 1 }} onChange={change} />);
  expect(await screen.findByLabelText('Pinned revision')).toHaveValue('1');
  expect(screen.getByRole('option', { name: /Follow up/ })).toBeDisabled();
  expect(screen.getByText('Lead with dates.')).toBeInTheDocument();
  expect(change).not.toHaveBeenCalled();
  fireEvent.change(screen.getByLabelText('Pinned revision'), { target: { value: '2' } });
  expect(change).toHaveBeenCalledWith({ skill_id: detail.skill_id, revision: 2 });
  fireEvent.change(screen.getByLabelText('Skill (optional)'), { target: { value: '' } });
  expect(change).toHaveBeenLastCalledWith(null);
});

it('never substitutes a different skill when a routine pin was deleted', async () => {
  const change = jest.fn();
  global.fetch = jest.fn().mockResolvedValueOnce(response([detail]));
  render(<SkillPicker value={{ skill_id: other.skill_id, revision: 3 }} onChange={change} />);
  await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('cannot run'));
  expect(screen.getByLabelText('Skill (optional)')).toHaveValue(other.skill_id);
  expect(change).not.toHaveBeenCalled();
});
