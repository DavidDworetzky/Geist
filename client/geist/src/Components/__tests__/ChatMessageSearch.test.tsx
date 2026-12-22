import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import ChatMessageSearch from '../ChatMessageSearch';

it('continues inside a chat without discarding earlier matches', async () => {
  const previous = global.fetch;
  const hit = { chat_id: 7, title: 'Notes', role: 'user', snippet: 'Blue' };
  const cursor = { chat_id: 7, turn_index: 0, role: 'ai' };
  const matches = Array.from({ length: 50 }, (_, i) => ({ ...hit, turn_index: 49 - i }));
  global.fetch = jest.fn()
    .mockResolvedValueOnce({ ok: true, json: async () => ({ matches, before_chat_id: null, resume_at: cursor }) })
    .mockResolvedValueOnce({ ok: false })
    .mockResolvedValueOnce({ ok: true, json: async () => ({
      matches: [{ ...hit, ...cursor, snippet: 'Blue final' }], before_chat_id: null,
    }) });
  try {
    render(<ChatMessageSearch query="Blue" folder="all" titles={{}} onOpen={jest.fn()} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Show more matches' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Could not search messages');
    expect(screen.getAllByText(/User · Blue/)).toHaveLength(50);
    fireEvent.click(screen.getByRole('button', { name: 'Show more matches' }));
    expect(await screen.findByText(/Blue final/)).toBeInTheDocument();
    expect(screen.getAllByRole('button')).toHaveLength(51);
    expect(global.fetch).toHaveBeenLastCalledWith('/agent/chat_sessions/search',
      expect.objectContaining({ body: expect.stringContaining(JSON.stringify(cursor)) }));
    expect(screen.queryByText('Show more matches')).not.toBeInTheDocument();
  } finally {
    global.fetch = previous;
  }
});
