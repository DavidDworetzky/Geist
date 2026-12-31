import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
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

describe('RoutinesSection', () => {
  beforeEach(() => {
    jest.restoreAllMocks();
    // @ts-ignore
    global.fetch = jest.fn();
  });

  it('shows queued work, last outcome and a blocked scheduler', async () => {
    (global.fetch as jest.Mock).mockImplementation((url: string) => {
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
    (global.fetch as jest.Mock).mockImplementation((url: string) => {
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
    (global.fetch as jest.Mock).mockImplementation((url: string, options?: RequestInit) => {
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
    (global.fetch as jest.Mock).mockImplementation((url: string, options?: RequestInit) => {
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
    expect(screen.getByText(/America\/Chicago/)).toBeInTheDocument();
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
    (global.fetch as jest.Mock).mockImplementation((url: string) => {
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
    (global.fetch as jest.Mock).mockImplementation((url: string, options?: RequestInit) => {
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
    (global.fetch as jest.Mock).mockImplementation((url: string, options?: RequestInit) => {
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

    await waitFor(() => {
      const putCall = (global.fetch as jest.Mock).mock.calls.find(
        ([url, opts]) => url === '/api/v1/routines/1' && opts?.method === 'PUT'
      );
      expect(putCall).toBeDefined();
      expect(JSON.parse(putCall[1].body)).toEqual({
        name: 'Renamed digest',
        prompt: 'Summarize my documents',
      });
    });
  });

  it('deletes a routine after confirmation', async () => {
    let deleted = false;
    (global.fetch as jest.Mock).mockImplementation((url: string, options?: RequestInit) => {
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
