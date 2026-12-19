import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import VideoLoras from './VideoLoras';

const original = global.fetch;
const entry = { name: 'Lake', id: 'a'.repeat(64), size: 120 };
const selection = { id: entry.id, weight: 0.75 };
const response = (entries: (typeof entry)[], loras: (typeof selection)[]) =>
  Promise.resolve({ ok: true, json: async () => ({ entries, defaults: { loras } }) } as Response);
afterEach(() => {
  global.fetch = original;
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

test('can disable or restore defaults even if the library is unavailable', async () => {
  global.fetch = jest.fn(async () => ({ ok: false, status: 403 }) as Response);
  const change = jest.fn();
  render(<VideoLoras model="wan-1.3b" change={change} />);
  fireEvent.click(screen.getByText('Disable LoRAs'));
  expect(change).toHaveBeenCalledWith([]);
  expect(await screen.findByRole('alert')).toHaveTextContent('Could not open');
  fireEvent.click(screen.getByText('Use saved defaults'));
  expect(change).toHaveBeenLastCalledWith(null);
});

test('one-off disabling, changing and restoring never write defaults', async () => {
  global.fetch = jest.fn(() => response([entry], [selection]));
  const change = jest.fn();
  render(<VideoLoras model="wan-1.3b" change={change} />);
  const strength = await screen.findByLabelText('Lake strength');
  expect(strength).toHaveValue(0.75);
  fireEvent.change(strength, { target: { value: '-0.5' } });
  expect(change).toHaveBeenLastCalledWith([{ id: entry.id, weight: -0.5 }]);
  fireEvent.click(screen.getByText('Disable LoRAs'));
  expect(change).toHaveBeenLastCalledWith([]);
  fireEvent.click(screen.getByText('Use saved defaults'));
  expect(change).toHaveBeenLastCalledWith(null);
  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(1));
});
