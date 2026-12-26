import React from 'react';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import RoutinesSection from '../RoutinesSection';

const routinesResponse = [
  {
    routine_id: 1,
    name: 'Morning digest',
    prompt: 'Summarize my documents',
    interval_minutes: 60,
    cron_expression: null,
    timezone: 'UTC',
    agent_type: null,
    model: null,
    enabled: true,
    last_run_at: null,
    next_run_at: '2026-08-02T13:00:00Z',
  },
];

const cronRoutineResponse = {
  routine_id: 2,
  name: 'Weekday briefing',
  prompt: 'Summarize priorities',
  interval_minutes: 60,
  cron_expression: '0 9 * * 1-5',
  timezone: 'America/Chicago',
  agent_type: 'online' as const,
  model: 'gpt-4o-mini',
  enabled: true,
  last_run_at: null,
  next_run_at: '2026-08-03T14:00:00Z',
};

const modelsResponse = {
  providers: {
    openai: [
      { id: 'gpt-4o-mini', name: 'GPT-4o Mini', provider: 'openai' },
    ],
    offline: [
      { id: 'Qwen/Qwen3-4B', name: 'Qwen 3 4B', provider: 'offline', local: true },
    ],
  },
};

const runsResponse = [
  {
    run_id: 10,
    routine_id: 1,
    trigger_type: 'schedule',
    scheduled_for: '2026-08-02T12:00:00Z',
    started_at: '2026-08-02T12:00:01Z',
    finished_at: '2026-08-02T12:00:10Z',
    status: 'succeeded',
    error: null,
    chat_id: 42,
    chat_url: '/chat/42',
  },
  {
    run_id: 9,
    routine_id: 1,
    trigger_type: 'manual',
    scheduled_for: '2026-08-02T11:00:00Z',
    started_at: '2026-08-02T11:00:01Z',
    finished_at: '2026-08-02T11:00:05Z',
    status: 'failed',
    error: 'Outbound cloud inference is blocked',
    chat_id: null,
    chat_url: null,
  },
];

const json = (value: unknown) => Promise.resolve({ ok: true, json: async () => value });
const health = {
  enabled: true, running: true, healthy: true, paused: false, blocked: false,
  draining: false, active_run_id: null, next_due_at: null, last_poll_at: null,
};

function mockRoutineFetch(respond: (url: string, options?: RequestInit) => Promise<unknown>) {
  (global.fetch as jest.Mock).mockImplementation((url: string, options?: RequestInit) => {
    if (url === '/api/v1/skills/' || url === '/api/v1/routines/suggestions') return json([]);
    if (url === '/api/v1/routines/scheduler/health') return json(health);
    if (url === '/api/v1/routines/preview') return json({ occurrences: ['2032-03-17T09:00:00Z'] });
    return respond(url, options);
  });
}

describe('RoutinesSection', () => {
  beforeEach(() => {
    jest.restoreAllMocks();
    // @ts-ignore
    global.fetch = jest.fn();
  });

  it('shows queued work, last outcome and a blocked scheduler', async () => {
    mockRoutineFetch((url: string) => {
      if (url === '/api/v1/models/') {
        return Promise.resolve({ ok: true, json: async () => modelsResponse });
      }
      return Promise.resolve({
        ok: true,
        json: async () => [{
          ...routinesResponse[0],
          run_once_requested: true,
          last_status: 'timed_out',
          last_error: 'Execution budget exhausted',
          scheduler_blocked: true,
        }],
      });
    });

    render(<RoutinesSection />);
    expect(await screen.findByRole('alert')).toHaveTextContent('stopped worker');
    expect(screen.getByText('Last run: timed_out')).toBeInTheDocument();
    expect(screen.getByText('Execution budget exhausted')).toBeInTheDocument();
    expect(screen.getByText('Queued for the next scheduler check.')).toBeInTheDocument();
  });

  it('lists routines from the API', async () => {
    mockRoutineFetch((url: string) => {
      if (url === '/api/v1/models/') {
        return Promise.resolve({ ok: true, json: async () => modelsResponse });
      }
      return Promise.resolve({ ok: true, json: async () => routinesResponse });
    });

    render(<RoutinesSection />);

    expect(screen.getByText(/Loading routines/i)).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText('Morning digest')).toBeInTheDocument();
    });
    expect(screen.getByText(/every 60 min/i)).toBeInTheDocument();
  });

  it('creates an interval routine and refreshes the list', async () => {
    let listCalls = 0;
    mockRoutineFetch((url: string, options?: RequestInit) => {
      if (url === '/api/v1/models/') {
        return Promise.resolve({ ok: true, json: async () => modelsResponse });
      }
      if (url === '/api/v1/routines/' && options?.method === 'POST') {
        return Promise.resolve({ ok: true, json: async () => routinesResponse[0] });
      }
      listCalls += 1;
      return Promise.resolve({
        ok: true,
        json: async () => (listCalls === 1 ? [] : routinesResponse),
      });
    });

    render(<RoutinesSection />);
    await screen.findByText(/No routines yet/i);

    fireEvent.change(screen.getByLabelText('Name'), {
      target: { value: 'Morning digest' },
    });
    fireEvent.change(screen.getByLabelText('Prompt'), {
      target: { value: 'Summarize my documents' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Create Routine' }));

    await waitFor(() => {
      expect(screen.getByText('Morning digest')).toBeInTheDocument();
    });

    const createCall = (global.fetch as jest.Mock).mock.calls.find(
      ([url, opts]) => url === '/api/v1/routines/' && opts?.method === 'POST'
    );
    expect(createCall).toBeDefined();
    expect(JSON.parse(createCall[1].body)).toEqual({
      name: 'Morning digest',
      prompt: 'Summarize my documents',
      interval_minutes: 60,
    });
  });

  it('creates a cron routine with timezone, runtime, and model choice', async () => {
    let listCalls = 0;
    mockRoutineFetch((url: string, options?: RequestInit) => {
      if (url === '/api/v1/models/') {
        return Promise.resolve({ ok: true, json: async () => modelsResponse });
      }
      if (url === '/api/v1/routines/' && options?.method === 'POST') {
        return Promise.resolve({ ok: true, json: async () => cronRoutineResponse });
      }
      listCalls += 1;
      return Promise.resolve({
        ok: true,
        json: async () => (listCalls === 1 ? [] : [cronRoutineResponse]),
      });
    });

    render(<RoutinesSection />);
    await screen.findByText(/No routines yet/i);

    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Weekday briefing' } });
    fireEvent.change(screen.getByLabelText('Prompt'), { target: { value: 'Summarize priorities' } });
    fireEvent.change(screen.getByLabelText('Schedule'), { target: { value: 'cron' } });
    fireEvent.change(screen.getByLabelText('Cron expression'), { target: { value: '0 9 * * 1-5' } });
    fireEvent.change(screen.getByLabelText('Time zone'), { target: { value: 'America/Chicago' } });
    fireEvent.change(screen.getByLabelText('Runtime'), { target: { value: 'online' } });
    await waitFor(() => {
      expect(screen.getByRole('option', { name: /GPT-4o Mini/i })).toBeInTheDocument();
    });
    fireEvent.change(screen.getByLabelText('Model'), { target: { value: 'gpt-4o-mini' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create Routine' }));

    await waitFor(() => {
      expect(screen.getByText('Weekday briefing')).toBeInTheDocument();
    });
    expect(screen.getByText('0 9 * * 1-5')).toBeInTheDocument();
    expect(within(screen.getByTestId('routine-2')).getByText(/America\/Chicago/)).toBeInTheDocument();
    expect(screen.getByText('online · gpt-4o-mini')).toBeInTheDocument();

    const createCall = (global.fetch as jest.Mock).mock.calls.find(
      ([url, opts]) => url === '/api/v1/routines/' && opts?.method === 'POST'
    );
    expect(JSON.parse(createCall[1].body)).toEqual({
      name: 'Weekday briefing',
      prompt: 'Summarize priorities',
      cron_expression: '0 9 * * 1-5',
      timezone: 'America/Chicago',
      agent_type: 'online',
      model: 'gpt-4o-mini',
    });
  });

  it('loads and displays run history with a link to the resulting chat session', async () => {
    mockRoutineFetch((url: string) => {
      if (url === '/api/v1/models/') {
        return Promise.resolve({ ok: true, json: async () => modelsResponse });
      }
      if (url.startsWith('/api/v1/routines/1/runs')) {
        return Promise.resolve({ ok: true, json: async () => runsResponse });
      }
      return Promise.resolve({ ok: true, json: async () => routinesResponse });
    });

    render(<RoutinesSection />);
    await screen.findByText('Morning digest');

    fireEvent.click(screen.getByRole('button', { name: 'History' }));

    const historyPanel = await screen.findByTestId('routine-history-1');
    await waitFor(() => {
      expect(historyPanel).toHaveTextContent('succeeded');
    });
    expect(historyPanel).toHaveTextContent('schedule');
    expect(historyPanel).toHaveTextContent('failed');
    expect(historyPanel).toHaveTextContent('Outbound cloud inference is blocked');
    const chatLink = screen.getByRole('link', { name: 'Open chat' });
    expect(chatLink).toHaveAttribute('href', '/chat/42');
  });

  it('refreshes after a mutation overlaps an in-flight list request', async () => {
    let resolveList!: (response: unknown) => void;
    let routineListCalls = 0;
    mockRoutineFetch((url: string, options?: RequestInit) => {
      if (url === '/api/v1/models/') {
        return Promise.resolve({ ok: true, json: async () => modelsResponse });
      }
      if (url === '/api/v1/routines/' && options?.method === 'POST') {
        return Promise.resolve({ ok: true, json: async () => routinesResponse[0] });
      }
      routineListCalls += 1;
      if (routineListCalls === 1) {
        return new Promise((resolve) => { resolveList = resolve; });
      }
      return Promise.resolve({ ok: true, json: async () => routinesResponse });
    });

    render(<RoutinesSection />);
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Morning digest' } });
    fireEvent.change(screen.getByLabelText('Prompt'), { target: { value: 'Summarize my documents' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create Routine' }));
    await waitFor(() => expect(screen.getByLabelText('Name')).toHaveValue(''));
    resolveList({ ok: true, json: async () => [] });
    expect(await screen.findByText('Morning digest')).toBeInTheDocument();
    expect(routineListCalls).toBe(2);
  });

  it('renaming an existing routine does not resend unchanged timing fields', async () => {
    mockRoutineFetch((url: string, options?: RequestInit) => {
      if (url === '/api/v1/models/') {
        return Promise.resolve({ ok: true, json: async () => modelsResponse });
      }
      if (url === '/api/v1/routines/1' && options?.method === 'PUT') {
        return Promise.resolve({
          ok: true,
          json: async () => ({ ...routinesResponse[0], name: 'Renamed digest' }),
        });
      }
      return Promise.resolve({ ok: true, json: async () => routinesResponse });
    });

    render(<RoutinesSection />);
    await screen.findByText('Morning digest');

    fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
    fireEvent.change(screen.getByLabelText('Name'), {
      target: { value: 'Renamed digest' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));

    const findUpdate = () => (global.fetch as jest.Mock).mock.calls.find(
      ([url, opts]) => url === '/api/v1/routines/1' && opts?.method === 'PUT'
    );
    await waitFor(() => expect(findUpdate()).toBeDefined());
    expect(JSON.parse(findUpdate()![1].body)).toEqual({
        name: 'Renamed digest',
        prompt: 'Summarize my documents',
    });
  });

  it('deletes a routine after confirmation', async () => {
    let deleted = false;
    mockRoutineFetch((url: string, options?: RequestInit) => {
      if (url === '/api/v1/models/') {
        return Promise.resolve({ ok: true, json: async () => modelsResponse });
      }
      if (url === '/api/v1/routines/1' && options?.method === 'DELETE') {
        deleted = true;
        return Promise.resolve({ ok: true, json: async () => ({ deleted: 1 }) });
      }
      return Promise.resolve({ ok: true, json: async () => (deleted ? [] : routinesResponse) });
    });
    jest.spyOn(window, 'confirm').mockReturnValue(true);

    render(<RoutinesSection />);
    await screen.findByText('Morning digest');

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));

    await waitFor(() => {
      expect(screen.getByText(/No routines yet/i)).toBeInTheDocument();
    });
    const deleteCall = (global.fetch as jest.Mock).mock.calls.find(
      ([url, opts]) => url === '/api/v1/routines/1' && opts?.method === 'DELETE'
    );
    expect(deleteCall).toBeDefined();
  });
});


const skill = { skill_id: 'f'.repeat(32), enabled: true, name: 'Summarize releases', current_revision: 3 };
const base = '/api/v1/routines/';

function change(label: string, value: string) {
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
}

function fillRoutine() {
  change('Name', 'Weekly summary');
  change('Prompt', 'Summarize new releases.');
}

function mockEditor(options: {
  items?: unknown[];
  proposals?: unknown[];
  activeRun?: number | null;
  accounts?: unknown[];
} = {}) {
  let proposals = options.proposals ?? [];
  let state = { ...health, active_run_id: options.activeRun ?? null };
  const writes: { path: string; body: any }[] = [];
  global.fetch = jest.fn(async (url: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    if (url === '/api/v1/skills/') return json([skill]);
    if (url === '/api/v1/skills/' + skill.skill_id) return json({
      ...skill, revisions: [
        { revision: 3, instructions: 'Current instructions' },
        { revision: 2, instructions: 'Previously approved instructions' },
      ],
    });
    if (url === '/api/v1/models/') return json(modelsResponse);
    if (url === '/api/v1/mcp/servers') return json(options.accounts ?? []);
    if (url === '/agent/tools') return json({
      tools: [{ name: 'docs.search' }, { name: 'docs.write', requires_per_call_approval: true }],
    });
    if (url === base + 'preview') return json({ occurrences: [body.run_at || '2099-03-17T09:00:00Z'] });
    if (init?.method !== 'GET') {
      writes.push({ path: url, body });
      if (url.endsWith('/accept') || url.endsWith('/dismiss')) proposals = [];
      if (url.endsWith('/pause')) state = { ...state, paused: true };
      if (url.endsWith('/resume')) state = { ...state, paused: false };
      if (url.includes('/cancel?')) state = { ...state, active_run_id: null };
    }
    if (url === base + 'suggestions') return json(proposals);
    if (url.startsWith(base + 'scheduler/')) return json(state);
    if (url.includes('/runs?')) return json([{
      ...runsResponse[0], missed_from: '2026-07-01T10:00Z', missed_through: '2026-07-04T10:00Z',
      skill_id: skill.skill_id, skill_revision: 2,
    }]);
    return json(options.items ?? []);
  }) as jest.Mock;
  return writes;
}

describe('Routine scheduling and review', () => {
  beforeEach(() => jest.restoreAllMocks());

  it('previews a future local date and saves the same absolute one-time instant', async () => {
    const writes = mockEditor();
    render(<RoutinesSection />);
    await screen.findByText('No routines yet.');
    fillRoutine();
    change('Schedule', 'once');
    change('Run at (local time)', '2000-01-01T10:00');
    const save = screen.getByRole('button', { name: 'Create Routine' });
    expect(save).toBeDisabled();
    change('Run at (local time)', '2099-06-01T10:00');
    change('After a missed run', 'skip');
    const instant = new Date('2099-06-01T10:00').toISOString();
    expect(await screen.findByText(/2099/)).toHaveAttribute('datetime', instant);
    expect(writes).toEqual([]);
    fireEvent.click(save);
    await waitFor(() => expect(writes).toHaveLength(1));
    expect(writes[0].body).toMatchObject({ run_at: instant, repeat_count: 1, missed_policy: 'skip' });
    expect(writes[0].body).not.toHaveProperty('cron_expression');
  });

  it.each(['interval', 'cron'])('keeps a one-run limit when changing a one-shot to %s', async mode => {
    const runAt = '2099-06-01T10:00:00Z';
    const writes = mockEditor({ items: [{
      ...routinesResponse[0], run_at: runAt, next_run_at: runAt, repeat_count: 1, scheduled_count: 0,
    }] });
    render(<RoutinesSection />);
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    change('Schedule', mode);
    change('Total scheduled runs', '1');
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    await waitFor(() => expect(writes).toHaveLength(1));
    expect(writes[0].body).toMatchObject({ run_at: null, repeat_count: 1 });
  });

  it('pins the chosen revision and limits the run to selected tools', async () => {
    const writes = mockEditor();
    render(<RoutinesSection />);
    await screen.findByRole('option', { name: skill.name });
    fillRoutine();
    change('Skill (optional)', skill.skill_id);
    await screen.findByLabelText('Pinned revision');
    change('Pinned revision', '2');
    expect(screen.getByText('Previously approved instructions')).toBeInTheDocument();
    change('Total scheduled runs', '0');
    expect(screen.getByRole('button', { name: 'Create Routine' })).toBeDisabled();
    change('Total scheduled runs', '2');
    fireEvent.click(screen.getByText('Run limits and tool access'));
    change('Model turns', '3');
    change('Tool calls', '2');
    change('Time limit (seconds)', '60');
    change('Tool access', 'selected');
    expect(screen.getByRole('button', { name: 'Create Routine' })).toBeDisabled();
    fireEvent.click(await screen.findByRole('checkbox', { name: 'docs.search' }));
    expect(screen.getByRole('checkbox', { name: /docs.write/ })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Create Routine' }));
    await waitFor(() => expect(writes).toHaveLength(1));
    expect(writes[0].body).toMatchObject({
      skill_id: skill.skill_id, skill_revision: 2, repeat_count: 2, max_turns: 3,
      max_tool_calls: 2, timeout_seconds: 60, allowed_tools: ['docs.search'],
    });
  });

  it('saves reviewed account versions and recipient restrictions without enabling a tool', async () => {
    const version = '2026-08-04T14:12:00';
    const writes = mockEditor({ accounts: [
      { name: 'Mail', account_label: 'Team', mcp_server_id: 4, enabled: true, update_date: version },
      { name: 'Inactive', mcp_server_id: 7, enabled: false, update_date: version },
    ] });
    render(<RoutinesSection />);
    await screen.findByRole('option', { name: skill.name });
    fillRoutine();
    fireEvent.click(screen.getByText('Run limits and tool access'));
    const create = screen.getByRole('button', { name: 'Create Routine' });
    expect(global.fetch).not.toHaveBeenCalledWith('/api/v1/mcp/servers', expect.anything());
    change('Connected accounts', 'selected');
    expect(create).toBeDisabled();
    fireEvent.click(await screen.findByLabelText('Mail · Team'));
    expect(screen.queryByText('Inactive')).not.toBeInTheDocument();
    change('External writes', 'selected');
    change('Allowed email addresses', 'invalid');
    expect(create).toBeDisabled();
    change('Allowed email addresses', 'Staff@Example.test, staff@example.test');
    fireEvent.click(create);
    await waitFor(() => expect(writes).toHaveLength(1));
    expect(writes[0].body.access).toEqual({
      profile: 'workspace', accounts: [{ id: 4, version }], recipients: ['staff@example.test'],
    });
    expect(writes[0].body.allowed_tools).toBeUndefined();
  });

  it('never checks a replacement account by ID and keeps explicit denial when editing', async () => {
    const writes = mockEditor({
      items: [{ ...routinesResponse[0], access: {
        profile: 'read_only', accounts: [{ id: 4, version: 'old' }, { id: 5, version: 'gone' }],
        recipients: [],
      } }],
      accounts: [{ name: 'New account', mcp_server_id: 4, enabled: true, update_date: 'new' }],
    });
    render(<RoutinesSection />);
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    fireEvent.click(screen.getByText('Run limits and tool access'));
    const updated = await screen.findByLabelText('New account');
    expect(updated).not.toBeChecked();
    expect(screen.getByLabelText('Read-only tools')).toBeChecked();
    expect(screen.getByLabelText('External writes')).toHaveValue('none');
    expect(screen.getByRole('button', { name: /unavailable connection #4/ })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /unavailable connection #5/ }));
    fireEvent.click(updated);
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    await waitFor(() => expect(writes).toHaveLength(1));
    expect(writes[0].body.access).toEqual({
      profile: 'read_only', accounts: [{ id: 4, version: 'new' }], recipients: [],
    });
  });

  it('requires separate approvals for a page and a predecessor before saving', async () => {
    const writes = mockEditor({ items: routinesResponse });
    render(<RoutinesSection />);
    await screen.findByText('Morning digest');
    fillRoutine();
    change('Public page to monitor', 'https://example.org/news');
    change('Result from another routine', '1');
    const save = screen.getByRole('button', { name: 'Create Routine' });
    expect(save).toBeDisabled();
    fireEvent.click(screen.getByLabelText(/Allow this routine to check/));
    expect(save).toBeDisabled();
    fireEvent.click(screen.getByLabelText(/Share the last successful result/));
    expect(save).toBeEnabled();
    change('Public page to monitor', 'https://example.org/releases');
    expect(save).toBeDisabled();
    fireEvent.click(screen.getByLabelText(/Allow this routine to check/));
    fireEvent.click(save);
    await waitFor(() => expect(writes).toHaveLength(1));
    expect(writes[0].body).toMatchObject({
      page_url: 'https://example.org/releases', predecessor_routine_id: 1,
      page_approved: true, predecessor_approved: true,
    });
  });

  it('reviews each saved input again when changing the receiving runtime or model', async () => {
    const writes = mockEditor({ items: [...routinesResponse, {
      ...routinesResponse[0], routine_id: 2, name: 'Weekly comparison', source_revision: 5,
      agent_type: 'local', page_url: 'https://example.org/releases', predecessor_routine_id: 1,
    }] });
    render(<RoutinesSection />);
    const card = await screen.findByTestId('routine-2');
    fireEvent.click(within(card).getByRole('button', { name: 'Edit' }));
    const save = screen.getByRole('button', { name: 'Save Changes' });
    const pageApproval = screen.getByLabelText(/Allow this routine to check/);
    const predecessorApproval = screen.getByLabelText(/Share the last successful result/);
    expect(save).toBeEnabled();
    change('Runtime', 'online');
    expect(pageApproval).not.toBeChecked();
    expect(predecessorApproval).not.toBeChecked();
    expect(save).toBeDisabled();
    fireEvent.click(pageApproval);
    fireEvent.click(predecessorApproval);
    expect(save).toBeEnabled();

    await screen.findByRole('option', { name: /GPT-4o Mini/i });
    change('Model', 'gpt-4o-mini');
    expect(pageApproval).not.toBeChecked();
    expect(predecessorApproval).not.toBeChecked();
    fireEvent.click(pageApproval);
    expect(save).toBeDisabled();
    fireEvent.click(predecessorApproval);
    fireEvent.click(save);
    await waitFor(() => expect(writes).toHaveLength(1));
    expect(writes[0]).toMatchObject({
      path: base + '2',
      body: {
        agent_type: 'online', model: 'gpt-4o-mini', expected_source_revision: 5,
        page_approved: true, predecessor_approved: true,
      },
    });
  });

  it('checks the original source revision when removing a saved page', async () => {
    const writes = mockEditor({ items: [{
      ...routinesResponse[0], source_revision: 7, page_url: 'https://example.org/releases',
    }] });
    render(<RoutinesSection />);
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    change('Public page to monitor', '');
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    await waitFor(() => expect(writes).toHaveLength(1));
    expect(writes[0].body).toMatchObject({ page_url: null, expected_source_revision: 7 });
    expect(writes[0].body).not.toHaveProperty('page_approved');
  });

  it.each(['accept', 'dismiss'])('only issues a suggestion decision after explicit %s', async action => {
    const writes = mockEditor({ proposals: [{
      ...routinesResponse[0], approval_status: 'pending', enabled: false, next_run_at: null,
      page_url: 'https://example.org/releases', max_turns: 5, max_tool_calls: 0, timeout_seconds: 60,
    }] });
    render(<RoutinesSection />);
    const accept = await screen.findByRole('button', { name: 'Accept schedule' });
    expect(accept).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Run Now' })).toBeNull();
    expect(writes).toEqual([]);
    if (action === 'accept') {
      fireEvent.click(screen.getByLabelText(/Allow scheduled checks/));
      fireEvent.click(accept);
    } else {
      fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }));
    }
    await waitFor(() => expect(screen.queryByText('Suggested routines')).toBeNull());
    expect(writes).toEqual([{
      path: base + 'suggestions/1/' + action,
      body: action === 'accept' ? { page_approved: true, predecessor_approved: false } : null,
    }]);
  });

  it('keeps active work separate from pause and targets cancellation by run ID', async () => {
    const writes = mockEditor({ activeRun: 32 });
    render(<RoutinesSection />);
    await screen.findByText('No routines yet.');
    fireEvent.click(await screen.findByRole('button', { name: 'Pause scheduler' }));
    const resume = await screen.findByRole('button', { name: 'Resume scheduler' });
    expect(screen.getByText('Active run #32')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel active run' }));
    await waitFor(() => expect(screen.queryByText('Active run #32')).toBeNull());
    fireEvent.click(resume);
    await screen.findByRole('button', { name: 'Pause scheduler' });
    expect(writes.map(request => request.path)).toEqual([
      base + 'scheduler/pause', base + 'scheduler/cancel?run_id=32', base + 'scheduler/resume',
    ]);
  });

  it('shows the preserved next occurrence, missed range, version and result link', async () => {
    mockEditor({ items: [{
      ...routinesResponse[0], repeat_count: 2, scheduled_count: 1, run_once_requested: true,
      scheduled_resume_at: '2098-08-03T15:00Z',
    }] });
    render(<RoutinesSection />);
    expect(await screen.findByText(/Next run:/)).toHaveTextContent('2098');
    expect(screen.getByText(/1 of 2 scheduled/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'History' }));
    expect(await screen.findByText(/Missed .* through /)).toBeInTheDocument();
    expect(screen.getByText(/Skill .* v2/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Open results' })).toHaveAttribute('href', '/activity');
  });

  it('preserves the saved instant on limit edits and rejects a total below spent slots', async () => {
    const writes = mockEditor({ items: [{
      ...routinesResponse[0], repeat_count: 5, scheduled_count: 3, next_run_at: '2097-01-01T09:00:00Z',
    }] });
    render(<RoutinesSection />);
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    change('Total scheduled runs', '2');
    const save = screen.getByRole('button', { name: 'Save Changes' });
    expect(save).toBeDisabled();
    expect(screen.getByText(/cannot be lower/)).toBeInTheDocument();
    change('Total scheduled runs', '4');
    change('After a missed run', 'skip');
    expect(screen.getByText(/2097/, { selector: 'time' })).toHaveAttribute('datetime', '2097-01-01T09:00:00Z');
    fireEvent.click(save);
    await waitFor(() => expect(writes).toHaveLength(1));
    expect(writes[0].body).toEqual({
      name: 'Morning digest', prompt: 'Summarize my documents', repeat_count: 4, missed_policy: 'skip',
    });
  });

  it('keeps existing routines manageable if suggested routines cannot be loaded', async () => {
    global.fetch = jest.fn(async (url: string) => {
      if (url === base + 'suggestions') return { ok: false, json: async () => null };
      if (url === base + 'scheduler/health') return json(health);
      if (url === base) return json(routinesResponse);
      if (url === base + 'preview') return json({ occurrences: [] });
      return json([]);
    }) as jest.Mock;
    render(<RoutinesSection />);
    expect(await screen.findByText('Morning digest')).toBeInTheDocument();
    expect(screen.getByText(/Could not refresh suggested routines/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Edit' })).toBeEnabled();
  });
});
