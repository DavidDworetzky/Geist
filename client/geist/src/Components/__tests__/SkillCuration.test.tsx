import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import SkillLibrary from '../SkillLibrary';
import { SkillDetail } from '../skillApi';

const original = global.fetch;
const base = '/api/v1/skills/';
const key = 'a'.repeat(32);
const created_at = '2026-12-26T18:00:00Z';
const before = 'List all actions.';
const after = 'List three actions.';
const proposal = {
  proposal_id: 'c'.repeat(32), action: 'revise', base_revision: 1,
  reason: 'Your correction replaces the exact passage you selected.',
  diff: '--- Current\n+++ Proposed\n-List all actions.\n+List three actions.',
};

function setup(enabled = false, pending = false) {
  let detail: SkillDetail = {
    skill_id: key, current_revision: 1, origin: 'manual', name: 'Notes', created_at,
    enabled: true, archived: false, pinned: false, revisions: [{
      instructions: before, revision: 1, origin: 'manual', restored_from: null, has_source: false, created_at,
    }],
  };
  const writes: [string, any][] = [];
  const overview = () => ({ enabled, pending: pending ? [key] : [], last_review_at: null });
  const request = (path: string, method: string, body: any) => {
    if (method !== 'GET') writes.push([path, body]);
    if (path === '') return [detail];
    if (path === key) return detail;
    if (path === 'curation') {
      if (method === 'PUT') {
        enabled = body.enabled;
        if (!enabled) pending = false;
      }
      return overview();
    }
    if (path === 'curation/review') return overview();
    if (path === key + '/curation') {
      return { use_count: 3, last_used_at: created_at, scheduled_revisions: [1], proposal: pending ? proposal : null };
    }
    if (path === key + '/curation/correction') {
      pending = true;
      return proposal;
    }
    if (path === key + '/curation/decision') {
      pending = false;
      if (body.decision === 'accept') detail = {
        ...detail, current_revision: 2, revisions: [
          { ...detail.revisions[0], revision: 2, origin: 'curation', instructions: after },
          ...detail.revisions,
        ],
      };
      return { ...detail };
    }
    if (path === key + '/curation/retention') {
      detail = { ...detail, pinned: body.action === 'pin', archived: body.action === 'archive',
        enabled: body.action !== 'archive' };
      return detail;
    }
    throw new Error('Unexpected skill route');
  };
  global.fetch = jest.fn(async (input, options) => {
    const payload = request(String(input).slice(base.length), options?.method || 'GET',
      options?.body && JSON.parse(String(options.body)));
    return { ok: true, json: async () => payload } as Response;
  });
  const onUnavailable = jest.fn();
  render(<SkillLibrary chatId={null} turns={[]} eligible={false} onClose={jest.fn()}
    onChoose={jest.fn()} onOpenSource={jest.fn()} onUnavailable={onUnavailable} />);
  return { writes, onUnavailable };
}

async function click(name: string | RegExp) {
  const button = await screen.findByRole('button', { name });
  await waitFor(() => expect(button).toBeEnabled());
  fireEvent.click(button);
}

afterEach(() => {
  global.fetch = original;
  jest.restoreAllMocks();
});

test('review is opt-in and a correction needs a separate approval', async () => {
  const { writes } = setup();
  await click(/Notes/);
  await click('Review or correct');
  expect(await screen.findByRole('button', { name: 'Enable local review' })).toBeVisible();
  expect(writes).toHaveLength(0);
  expect(screen.queryByLabelText('Correction')).toBeNull();
  await click('Enable local review');
  expect(await screen.findByText(/3 completed uses/)).toBeVisible();
  expect(screen.getByText(/Scheduled versions · v1/)).toBeVisible();
  fireEvent.change(screen.getByLabelText(/Existing passage/), { target: { value: 'all' } });
  fireEvent.change(screen.getByLabelText('Correction'), { target: { value: 'three' } });
  await click('Propose correction');
  expect(await screen.findByText('-List all actions.')).toBeVisible();
  expect(screen.getByText('+List three actions.')).toBeVisible();
  expect(screen.getByText(proposal.reason)).toBeVisible();
  expect(writes).toEqual([
    ['curation', { enabled: true }],
    [key + '/curation/correction', { expected_revision: 1, replacing: 'all', correction: 'three' }],
  ]);
  await click('Approve new revision');
  expect(await screen.findByText(after)).toBeVisible();
  expect(writes[2]).toEqual([key + '/curation/decision', {
    expected_revision: 1, proposal_id: proposal.proposal_id, decision: 'accept',
  }]);
  await click('Back to library');
  expect(screen.getByLabelText('Preview revision')).toHaveValue('2');
  expect(screen.getByRole('option', { name: /v1 · Written here/ })).toBeVisible();
});

test('rejecting a pending change preserves the old revision and disabling clears only after confirmation', async () => {
  const { writes } = setup(true, true);
  const confirm = jest.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
  await click('Review skills');
  await click('Reject proposal');
  expect(await screen.findByText(/Proposal rejected/)).toBeVisible();
  expect(await screen.findByText(before)).toBeVisible();
  expect(writes[0][1].decision).toBe('reject');
  await click('Review now');
  expect(await screen.findByText(/Reviewed up to 12 skills/)).toBeVisible();
  await click('Turn off and clear review data');
  expect(writes).toHaveLength(2);
  await click('Turn off and clear review data');
  expect(await screen.findByRole('button', { name: 'Enable local review' })).toBeVisible();
  expect(writes[2]).toEqual(['curation', { enabled: false }]);
  expect(confirm).toHaveBeenCalledTimes(2);
});

test('pinned skills disable archive and archived instructions can be restored', async () => {
  const { onUnavailable } = setup();
  jest.spyOn(window, 'confirm').mockReturnValue(true);
  await click(/Notes/);
  await click('Pin skill');
  await screen.findByRole('button', { name: 'Unpin skill' });
  expect(screen.getByRole('button', { name: 'Archive skill' })).toBeDisabled();
  expect(screen.getByRole('button', { name: 'Delete' })).toBeDisabled();
  await click('Unpin skill');
  await click('Archive skill');
  await screen.findByRole('button', { name: 'Restore to library' });
  expect(onUnavailable).toHaveBeenCalledWith(key);
  expect(screen.queryByRole('button', { name: 'Use for next message' })).toBeNull();
  await click('Back to active skills');
  await click('Archived (1)');
  await click(/Notes/);
  await click('Restore to library');
  expect(await screen.findByRole('button', { name: 'Use for next message' })).toBeEnabled();
  expect(screen.getByText(before)).toBeVisible();
});
