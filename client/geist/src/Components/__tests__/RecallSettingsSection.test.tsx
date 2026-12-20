import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import RecallSettingsSection from '../RecallSettingsSection';
import CitedAnswer from '../CitedAnswer';
import type { ChatPair } from '../../chatTypes';

const initial = {
  enabled: false, automatic: false, unlocked: true, runtime_ready: true,
  status: 'not_installed', model: 'Multilingual E5 Small', size: 487725595,
  downloaded: 0, phase: 'idle', total: 0, completed: 0, deferred: 0,
};
const reply = (body: unknown) => Promise.resolve({ ok: true, json: async () => body } as Response);
const original = global.fetch;
afterEach(() => { global.fetch = original; });

it('downloads only after explicit confirmation and reports progress', async () => {
  const fetchMock = jest.fn().mockReturnValueOnce(reply(initial))
    .mockReturnValueOnce(reply({ ...initial, status: 'downloading', downloaded: 1234 }));
  global.fetch = fetchMock;
  render(<RecallSettingsSection />);
  fireEvent.click(await screen.findByText('Download model'));
  expect(screen.getByText(/488 MB.*from Hugging Face/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Semantic recall' })).toBeDisabled();
  fireEvent.click(screen.getByText('Cancel'));
  expect(fetchMock).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByText('Download model'));
  fireEvent.click(screen.getByText('Confirm download'));
  expect(await screen.findByRole('progressbar')).toHaveValue(1234);
  expect(fetchMock).toHaveBeenLastCalledWith('/api/v1/recall', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ action: 'download', consent: true }),
  }));
});

it('enables, shows indexing progress and disables before cleanup', async () => {
  const installed = { ...initial, status: 'installed' };
  const fetchMock = jest.fn().mockReturnValueOnce(reply(installed))
    .mockReturnValueOnce(reply({ ...installed, enabled: true, automatic: true, phase: 'indexing', total: 4, completed: 2 }))
    .mockReturnValueOnce(reply(installed));
  global.fetch = fetchMock;
  render(<RecallSettingsSection />);
  const toggle = await screen.findByRole('button', { name: 'Semantic recall' });
  fireEvent.click(toggle);
  expect(await screen.findByText('Indexing 2 of 4 chats...')).toBeInTheDocument();
  expect(screen.queryByText('Remove model')).not.toBeInTheDocument();
  fireEvent.click(toggle);
  expect(await screen.findByText('Remove model')).toBeInTheDocument();
  expect(fetchMock.mock.calls.slice(1).map(([, options]) => JSON.parse(options.body).action))
    .toEqual(['enable', 'disable']);
});

it('keeps keyword-only search available without a local runtime', async () => {
  global.fetch = jest.fn(() => reply({ ...initial, runtime_ready: false, unlocked: false }));
  render(<RecallSettingsSection />);
  expect(await screen.findByText(/needs the local-transformers runtime/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Semantic recall' })).toBeDisabled();
  expect(screen.getByText('Download model')).toBeDisabled();
});

it('labels semantic citations and resolves only the saved source number', async () => {
  const source = { number: 1, version: 'semantic-v1', chat_id: 9, source_id: 'b'.repeat(64) };
  const turn = { ai: 'By rail [1]', status: 'completed', run_id: 'run',
    tool_calls: [{ name: 'history.search', status: 'succeeded', preview: { sources: [source] } }] } as ChatPair;
  const fetchMock = jest.fn(() => reply({ ...source, snippet: 'Take the train', title: 'Trip',
    role: 'user', timestamp: null, turn_index: 0, turn_id: 'abc' }));
  global.fetch = fetchMock;
  render(<CitedAnswer turn={turn} chatId={5} onOpen={jest.fn()} />);
  fireEvent.click(screen.getByRole('button', { name: 'Preview source 1' }));
  expect(await screen.findByText('Take the train')).toBeInTheDocument();
  expect(screen.getByText(/Semantic match/)).toBeInTheDocument();
  await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/agent/chat_sessions/citations/resolve',
    expect.objectContaining({ body: JSON.stringify({ destination_chat_id: 5, run_id: 'run', number: 1 }) })));
});

it('recovers from repeated polling errors without retrying a command', async () => {
  jest.useFakeTimers();
  try {
    const active = { ...initial, enabled: true, automatic: true, status: 'installed' };
    const fetchMock = jest.fn().mockResolvedValueOnce(await reply({ ...active, phase: 'starting' }))
      .mockRejectedValueOnce(new Error()).mockResolvedValueOnce({ ok: false, status: 503 })
      .mockResolvedValueOnce(await reply({ ...active, phase: 'ready' }));
    global.fetch = fetchMock;
    render(<RecallSettingsSection />);
    await screen.findByText('Preparing semantic search...');
    await act(async () => { jest.advanceTimersByTime(1500); });
    expect(screen.getByText(/Retrying automatically/)).toBeInTheDocument();
    await act(async () => { jest.advanceTimersByTime(10000); });
    await act(async () => { jest.advanceTimersByTime(10000); });
    expect(screen.getByText(/Up to date/)).toBeInTheDocument();
    expect(fetchMock.mock.calls.every(([, options]) => !options.method)).toBe(true);
  } finally {
    jest.useRealTimers();
  }
});

it.each([
  [403, /local operator with settings access/],
  [409, /local SQLite workspace/],
] as const)('explains unavailable controls for status %i', async (status, reason) => {
  global.fetch = jest.fn().mockResolvedValue({ ok: false, status });
  render(<RecallSettingsSection />);
  expect(await screen.findByText(reason)).toBeInTheDocument();
  expect(screen.queryByRole('button')).not.toBeInTheDocument();
});

it('shows a recoverable command conflict without treating SQLite as unsupported', async () => {
  global.fetch = jest.fn().mockResolvedValueOnce(await reply({ ...initial, status: 'installed' }))
    .mockResolvedValueOnce({ ok: false, status: 409, json: async () => ({ detail: 'Wait for the active encoder to stop.' }) });
  render(<RecallSettingsSection />);
  fireEvent.click(await screen.findByRole('button', { name: 'Semantic recall' }));
  expect(await screen.findByText('Wait for the active encoder to stop.')).toBeInTheDocument();
  expect(screen.getByText('Retry')).toBeInTheDocument();
});
