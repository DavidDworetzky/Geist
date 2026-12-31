import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import ChatTextArea from '../ChatTextArea';
import type { ChatPair } from '../../chatTypes';

const first = { number: 1, chat_id: 77, source_id: 'a'.repeat(64) };
const second = { number: 2, chat_id: 78, source_id: 'b'.repeat(64) };
const match = {
  ...first, title: 'Design review', turn_id: 'turn-1', turn_index: 3, role: 'user',
  timestamp: '2026-01-01T12:00:00Z', snippet: 'Pick <blue>.',
};
const turn: ChatPair = {
  run_id: 'answer', user: 'What did we decide?', ai: 'Blue [1]. See [2].', status: 'completed',
  tool_calls: [{
    id: 'call', name: 'history.search', status: 'succeeded', arguments: { query: 'blue' },
    preview: { sources: [first, second] },
  }],
};

const originalFetch = global.fetch;
const response = (data: unknown) => ({ ok: true, json: async () => data } as Response);

afterEach(() => { global.fetch = originalFetch; });

it('keeps unverified markers, code and links literal and lists sources without fetching them', () => {
  global.fetch = jest.fn();
  const answer = { ...turn, ai: 'Blue [1] and [3]. `[1]` [2](example)\n```\n[2]\n```' };
  render(<ChatTextArea chatHistory={[answer]} chatId={42} onOpenSource={jest.fn()} />);
  expect(screen.getAllByRole('button', { name: /Preview source/ })).toHaveLength(1);
  expect(screen.getByText(/and \[3\]/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: /2 sources/ }));
  expect(screen.getByRole('button', { name: 'Source 2' })).toBeInTheDocument();
  expect(global.fetch).not.toHaveBeenCalled();
});

it('binds a freshly completed answer to server references and resolves again before opening', async () => {
  const onOpen = jest.fn();
  global.fetch = jest.fn().mockResolvedValueOnce(response(match))
    .mockResolvedValueOnce(response({ ...match, turn_index: 5 }));
  render(<ChatTextArea chatHistory={[{ ...turn, status: undefined }]} chatId={42} onOpenSource={onOpen} />);
  fireEvent.click(screen.getByRole('button', { name: 'Preview source 1' }));
  expect(await screen.findByText('Pick <blue>.')).toBeInTheDocument();
  expect(screen.getByText('Design review')).toBeInTheDocument();
  expect(global.fetch).toHaveBeenCalledWith('/agent/chat_sessions/citations/resolve',
    expect.objectContaining({
      method: 'POST', cache: 'no-store',
      body: JSON.stringify({ destination_chat_id: 42, run_id: 'answer', number: 1 }),
    }));
  expect(onOpen).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Open original message' }));
  await waitFor(() => expect(onOpen).toHaveBeenCalledWith(expect.objectContaining({ chat_id: 77, turn_index: 5 })));
  expect(global.fetch).toHaveBeenCalledTimes(2);
});

it('clears the preview if the source is revoked or changed before navigation', async () => {
  const onOpen = jest.fn();
  global.fetch = jest.fn().mockResolvedValueOnce(response(match))
    .mockResolvedValueOnce({ ok: false, status: 404 });
  render(<ChatTextArea chatHistory={[turn]} chatId={42} onOpenSource={onOpen} />);
  fireEvent.click(screen.getByRole('button', { name: 'Preview source 1' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Open original message' }));
  expect(await screen.findByText(/source is no longer available/)).toBeInTheDocument();
  expect(screen.queryByText('Pick <blue>.')).not.toBeInTheDocument();
  expect(onOpen).not.toHaveBeenCalled();
});

it('ignores stale responses and mismatched source IDs', async () => {
  let finish!: (value: Response) => void;
  global.fetch = jest.fn().mockImplementationOnce(() => new Promise<Response>(resolve => { finish = resolve; }))
    .mockResolvedValueOnce(response({ ...match, chat_id: second.chat_id }));
  render(<ChatTextArea chatHistory={[turn]} chatId={42} onOpenSource={jest.fn()} />);
  fireEvent.click(screen.getByRole('button', { name: 'Preview source 1' }));
  fireEvent.click(screen.getByRole('button', { name: 'Source 2' }));
  expect(await screen.findByText(/source is no longer available/)).toBeInTheDocument();
  await act(async () => { finish(response(match)); });
  expect(screen.queryByText('Pick <blue>.')).not.toBeInTheDocument();
});

it('does not activate unbacked, incomplete or ambiguous answers', () => {
  const [call] = turn.tool_calls!;
  const turns: ChatPair[] = [
    { ...turn, tool_calls: [] },
    { ...turn, status: 'streaming' },
    { ...turn, tool_calls: [{ ...call, status: 'failed' }] },
    { ...turn, tool_calls: [{ ...call, name: 'documents.search' }] },
    { ...turn, tool_calls: [{ ...call, preview: { sources: [first, first] } }] },
    { ...turn, tool_calls: [call, { ...call, id: 'second' }] },
  ];
  render(<ChatTextArea chatHistory={turns.map((item, i) => ({ ...item, run_id: String(i) }))}
    chatId={42} onOpenSource={jest.fn()} />);
  expect(screen.queryByRole('button', { name: /Preview source/ })).not.toBeInTheDocument();
});
