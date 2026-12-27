import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import ReviewPanel from './ReviewPanel';

jest.mock('../Hooks/useGetChatSessions', () => () => ({
  chatSessions: [{ chat_id: 5, create_date: '2026-12-25' }], hasMore: false,
}));

const options = {
  sources: [{ key: 'selected', label: 'Turn 1', text: 'Only this excerpt.' }],
  routes: [{ key: 'local', model: 'Local', mode: 'local', provider: 'This device' },
    { key: 'online', model: 'Other', mode: 'online', provider: 'Example' }],
  tools: ['documents.search'], root: null,
};

const original = global.fetch;

beforeEach(() => {
  global.fetch = jest.fn().mockResolvedValueOnce({ ok: true, json: async () => options });
});

afterEach(() => { global.fetch = original; });

test('confirms the exact online context including optional read access', async () => {
  render(<MemoryRouter initialEntries={['/agents?chat=5#review']}><ReviewPanel /></MemoryRouter>);
  fireEvent.change(await screen.findByLabelText('Reviewer model'), { target: { value: 'online' } });
  const button = screen.getByRole('button', { name: 'Review and save to chat' });
  const confirm = screen.getByLabelText(/Send questions.*Example/);
  expect(button).toBeDisabled();
  fireEvent.click(confirm);
  expect(button).toBeEnabled();
  fireEvent.click(screen.getByLabelText('documents.search'));
  expect(button).toBeDisabled();
  fireEvent.click(confirm);
  (global.fetch as jest.Mock).mockResolvedValueOnce({ ok: false, json: async () => ({ detail: 'Refresh the selection.' }) });
  fireEvent.click(button);
  expect(await screen.findByRole('alert')).toHaveTextContent('Refresh the selection.');
  const [url, init] = (global.fetch as jest.Mock).mock.calls[1];
  expect(url).toBe('/api/v1/reviews/5');
  expect(JSON.parse(init.body)).toMatchObject({ confirm_online: true, sources: ['selected'], route: 'online', tools: ['documents.search'] });
  expect(confirm).not.toBeChecked();
});

test('limits local research to three questions and aborts on stop', async () => {
  render(<MemoryRouter initialEntries={['/agents?chat=5#review']}><ReviewPanel /></MemoryRouter>);
  const add = await screen.findByRole('button', { name: 'Add a question' });
  fireEvent.click(add);
  fireEvent.click(add);
  expect(screen.getByText(/one at a time/)).toBeVisible();
  expect(screen.queryByText('Add a question')).not.toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Question 2'), { target: { value: 'Check other evidence.' } });
  fireEvent.change(screen.getByLabelText('Question 3'), { target: { value: 'Consider uncertainties.' } });
  (global.fetch as jest.Mock).mockImplementationOnce((_, init) => new Promise((resolve, reject) => {
    init.signal.addEventListener('abort', () => reject(new Error('stopped')));
  }));
  fireEvent.click(screen.getByText('Review and save to chat'));
  fireEvent.click(await screen.findByText('Stop review'));
  await waitFor(() => expect(screen.getByText('Review and save to chat')).toBeEnabled());
  expect((global.fetch as jest.Mock).mock.calls[1][1].signal.aborted).toBe(true);
});
