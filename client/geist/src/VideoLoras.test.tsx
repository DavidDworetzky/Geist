import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import VideoLoras from './VideoLoras';

const original = global.fetch;
const entry = { name: 'Lake', id: 'a'.repeat(64), size: 120 };
const selection = { id: entry.id, weight: 0.75 };
const response = (entries: (typeof entry)[], loras: (typeof selection)[]) =>
  Promise.resolve({ ok: true, json: async () => ({ entries, defaults: { loras } }) } as Response);
afterEach(() => {
  global.fetch = original;
  jest.restoreAllMocks();
});

test('imports a selected local file and saves a weighted model default separately', async () => {
  const fetcher = jest
    .fn()
    .mockImplementationOnce(() => response([], []))
    .mockImplementationOnce(() => response([entry], []))
    .mockImplementationOnce(() => response([entry], [selection]));
  global.fetch = fetcher;
  render(<VideoLoras model="wan-1.3b" />);
  fireEvent.click(screen.getByText('Manage video LoRAs'));
  const file = new File(['test'], 'Lake.safetensors');
  fireEvent.change(await screen.findByLabelText('Choose LoRA file'), { target: { files: [file] } });
  fireEvent.click(screen.getByText('Import LoRA'));
  fireEvent.click(await screen.findByRole('checkbox', { name: 'Lake' }));
  const [url, init] = fetcher.mock.calls[1];
  expect(url).toBe('/api/v1/media/loras/wan-1.3b');
  expect(init.method).toBe('POST');
  expect(init.body.get('file')).toBe(file);
  expect(init.body.get('name')).toBe('Lake');
  fireEvent.change(screen.getByLabelText('Lake strength'), { target: { value: '0.75' } });
  fireEvent.click(screen.getByText('Save LoRA defaults'));
  await screen.findByText('LoRA defaults saved.');
  expect(fetcher.mock.calls[2][1].method).toBe('PUT');
  expect(JSON.parse(fetcher.mock.calls[2][1].body)).toEqual({ loras: [selection] });
});

test('removing requires confirmation and drops only the removed adapter from the draft', async () => {
  const other = { ...entry, id: 'b'.repeat(64), name: 'Sky' };
  const confirm = jest
    .spyOn(window, 'confirm')
    .mockReturnValueOnce(false)
    .mockReturnValueOnce(true);
  const fetcher = jest
    .fn()
    .mockImplementationOnce(() => response([entry, other], [selection]))
    .mockImplementationOnce(() => response([other], []))
    .mockImplementationOnce(() => response([other], [{ id: other.id, weight: 1 }]));
  global.fetch = fetcher;
  render(<VideoLoras model="wan-1.3b" />);
  fireEvent.click(screen.getByText('Manage video LoRAs'));
  fireEvent.click(await screen.findByLabelText('Sky'));
  const remove = screen.getAllByText('Remove')[0];
  fireEvent.click(remove);
  expect(confirm).toHaveBeenCalledWith(expect.stringContaining('Lake'));
  expect(fetcher).toHaveBeenCalledTimes(1);
  expect(screen.getByLabelText('Lake')).toBeChecked();
  fireEvent.click(remove);
  await screen.findByText('Removed from library.');
  expect(fetcher.mock.calls[1]).toEqual([
    '/api/v1/media/loras/wan-1.3b/' + entry.id,
    { method: 'DELETE' },
  ]);
  expect(screen.queryByLabelText('Lake')).toBeNull();
  expect(screen.getByLabelText('Sky')).toBeChecked();
  fireEvent.click(screen.getByText('Save LoRA defaults'));
  await screen.findByText('LoRA defaults saved.');
  expect(JSON.parse(fetcher.mock.calls[2][1].body).loras).toEqual([{ id: other.id, weight: 1 }]);
});

test.each([
  [
    {
      ok: false,
      json: async () => {
        throw new SyntaxError('invalid JSON');
      },
    },
    'Could not update',
  ],
  [{ ok: false, json: async () => ({ detail: 'File is too large' }) }, 'File is too large'],
  [
    { ok: true, json: async () => ({ entries: [null], defaults: { loras: [] } }) },
    'unreadable LoRA library',
  ],
])('keeps the draft on a failed or malformed save %#', async (res, message) => {
  global.fetch = jest
    .fn()
    .mockImplementationOnce(() => response([entry], [selection]))
    .mockResolvedValueOnce(res);
  render(<VideoLoras model="wan-1.3b" />);
  fireEvent.click(screen.getByText('Manage video LoRAs'));
  fireEvent.change(await screen.findByLabelText('Lake strength'), { target: { value: '-1' } });
  fireEvent.click(screen.getByText('Save LoRA defaults'));
  expect(await screen.findByRole('alert')).toHaveTextContent(message as string);
  expect(screen.getByLabelText('Lake strength')).toHaveValue('-1');
  expect(screen.getByText('Save LoRA defaults')).toBeEnabled();
});

test('keeps partial strength text and saves only a valid number', async () => {
  const fetcher = jest.fn().mockImplementation(() => response([entry], [selection]));
  global.fetch = fetcher;
  render(<VideoLoras model="wan-1.3b" />);
  fireEvent.click(screen.getByText('Manage video LoRAs'));
  const strength = await screen.findByLabelText('Lake strength');
  const save = screen.getByText('Save LoRA defaults');
  userEvent.clear(strength);
  expect(strength).toHaveValue('');
  expect(save).toBeDisabled();
  for (const part of ['-', '0', '.']) {
    userEvent.type(strength, part);
    expect(save).toBeDisabled();
  }
  expect(strength).toHaveValue('-0.');
  userEvent.type(strength, '5');
  expect(strength).toHaveValue('-0.5');
  fireEvent.click(save);
  await screen.findByText('LoRA defaults saved.');
  expect(JSON.parse(fetcher.mock.calls[1][1].body).loras).toEqual([{ id: entry.id, weight: -0.5 }]);
});

test('a failed reopen leaves no previous library or draft available', async () => {
  global.fetch = jest
    .fn()
    .mockImplementationOnce(() => response([entry], [selection]))
    .mockResolvedValueOnce({ ok: false, json: async () => ({}) });
  render(<VideoLoras model="wan-1.3b" />);
  const toggle = screen.getByText('Manage video LoRAs');
  fireEvent.click(toggle);
  fireEvent.change(await screen.findByLabelText('Lake strength'), { target: { value: '-1' } });
  fireEvent.click(toggle);
  fireEvent.click(toggle);
  expect(screen.queryByLabelText('Lake strength')).toBeNull();
  expect(await screen.findByRole('alert')).toHaveTextContent('Could not open');
  expect(screen.queryByText('Save LoRA defaults')).toBeNull();
  expect(screen.queryByLabelText('Choose LoRA file')).toBeNull();
});

test('switching models discards cached entries and drafts', async () => {
  global.fetch = jest
    .fn()
    .mockImplementationOnce(() => response([entry], [selection]))
    .mockImplementationOnce(() => response([{ ...entry, name: 'Other' }], [selection]));
  const { rerender } = render(<VideoLoras model="wan-1.3b" />);
  fireEvent.click(screen.getByText('Manage video LoRAs'));
  fireEvent.change(await screen.findByLabelText('Lake strength'), { target: { value: '-1' } });
  rerender(<VideoLoras model="another" />);
  expect(screen.queryByText('Lake')).toBeNull();
  expect(await screen.findByLabelText('Other strength')).toHaveValue('0.75');
  expect(screen.getByText('Save LoRA defaults')).toBeDisabled();
});

test('can disable or restore defaults even if the library is unavailable', async () => {
  global.fetch = jest.fn(
    async () => ({ ok: false, status: 403, json: async () => ({}) }) as Response,
  );
  const change = jest.fn();
  render(<VideoLoras model="wan-1.3b" change={change} />);
  fireEvent.click(screen.getByText('Disable LoRAs'));
  expect(change).toHaveBeenCalledWith([]);
  expect(await screen.findByRole('alert')).toHaveTextContent('Could not open');
  fireEvent.click(screen.getByText('Use saved defaults'));
  expect(change).toHaveBeenLastCalledWith(null);
});

test('missing overrides can be removed individually without losing other weights', async () => {
  global.fetch = jest.fn(() => response([entry], []));
  const change = jest.fn();
  const missing = { id: 'b'.repeat(64), weight: 1 };
  const other = { id: 'c'.repeat(64), weight: -1 };
  const value = [missing, selection, other];
  const { rerender } = render(<VideoLoras model="wan-1.3b" value={value} change={change} />);
  expect(screen.queryByText(/Missing LoRA/)).toBeNull();
  fireEvent.click(await screen.findByRole('button', { name: 'Remove missing LoRA bbbbbbbb' }));
  expect(change).toHaveBeenCalledWith([selection, other]);
  rerender(<VideoLoras model="wan-1.3b" value={[selection, other]} change={change} />);
  expect(screen.getByRole('alert')).toHaveTextContent('Missing LoRA · cccccccc');
  expect(screen.getByLabelText('Lake strength')).toHaveValue('0.75');
  expect(global.fetch).toHaveBeenCalledTimes(1);
});

test('one-off disabling, changing and restoring never write defaults', async () => {
  global.fetch = jest.fn(() => response([entry], [selection]));
  const change = jest.fn();
  render(<VideoLoras model="wan-1.3b" change={change} />);
  const strength = await screen.findByLabelText('Lake strength');
  expect(strength).toHaveValue('0.75');
  fireEvent.change(strength, { target: { value: '-0.5' } });
  expect(change).toHaveBeenLastCalledWith([{ id: entry.id, weight: '-0.5' }]);
  fireEvent.click(screen.getByText('Disable LoRAs'));
  expect(change).toHaveBeenLastCalledWith([]);
  fireEvent.click(screen.getByText('Use saved defaults'));
  expect(change).toHaveBeenLastCalledWith(null);
  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(1));
});
