import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import MediaGallery, { MediaCard, MediaComposer, MediaSettings } from './Media';

const originalFetch = global.fetch;
const profile = {
  id: 'wan-1.3b',
  kind: 'video',
  title: 'Wan',
  installed: true,
  supported: true,
  defaults: {
    size: '832x480',
    steps: 28,
    seconds: 5,
    seed: null,
    guidance: 4,
    negative_prompt: '',
    sampler: 'dpm++2m',
    scheduler: 'simple',
    flow_shift: 5,
  },
  sizes: ['832x480'],
  components: ['weights'],
  bytes: 100,
  missing: 0,
};
const response = (data: unknown) =>
  Promise.resolve({ ok: true, json: async () => data } as Response);
afterEach(() => {
  global.fetch = originalFetch;
});

test('sends a local one-time video request without changing the default or calling chat', async () => {
  const done = jest.fn();
  const fetcher = jest
    .fn()
    .mockImplementationOnce(() => response([profile]))
    .mockImplementationOnce(() => response({ chat_id: 12 }));
  global.fetch = fetcher;
  Object.defineProperty(window, 'crypto', {
    configurable: true,
    value: { randomUUID: () => 'test-request' },
  });
  render(
    <MemoryRouter>
      <MediaComposer kind="video" defaults={{ video_model: null }} chatId={null} done={done} />
    </MemoryRouter>,
  );
  const prompt = await screen.findByLabelText('Generation prompt');
  fireEvent.change(prompt, { target: { value: 'Waves' } });
  expect(screen.getByText('Generate video')).toBeDisabled();
  fireEvent.click(screen.getByRole('checkbox'));
  fireEvent.click(screen.getByText('Advanced'));
  expect(screen.getByRole('dialog', { name: 'Advanced video settings' })).toBeVisible();
  fireEvent.change(screen.getByLabelText('Steps'), { target: { value: '9' } });
  fireEvent.click(screen.getByText('Cancel'));
  expect(screen.queryByRole('dialog')).toBeNull();
  fireEvent.click(screen.getByText('Advanced'));
  expect(screen.getByLabelText('Steps')).toHaveValue(28);
  fireEvent.change(screen.getByLabelText('Steps'), { target: { value: '12' } });
  fireEvent.click(screen.getByText('Reset preset'));
  expect(screen.getByLabelText('Steps')).toHaveValue(28);
  fireEvent.change(screen.getByLabelText('Seed'), { target: { value: '42' } });
  fireEvent.click(screen.getByText('Apply'));
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(prompt).toHaveValue('Waves');
  fireEvent.change(screen.getByLabelText('Seconds'), { target: { value: '3' } });
  fireEvent.click(screen.getByText('Generate video'));
  await waitFor(() => expect(done).toHaveBeenCalledWith(12));
  expect(fetcher.mock.calls[1][0]).toBe('/api/v1/media/jobs');
  expect(JSON.parse(fetcher.mock.calls[1][1].body)).toMatchObject({
    prompt: 'Waves',
    seconds: 3,
    seed: 42,
    steps: 28,
    sampler: 'dpm++2m',
    guidance: 4,
    flow_shift: 5,
    model: 'wan-1.3b',
  });
  expect(fetcher).toHaveBeenCalledTimes(2);
});

test('recovers after a transient generation poll error', async () => {
  const fetcher = jest
    .fn()
    .mockRejectedValueOnce(new Error('temporarily offline'))
    .mockImplementationOnce(() =>
      response({ kind: 'image', status: 'succeeded', bytes: 100, recipe: { prompt: 'Lake' } }),
    );
  global.fetch = fetcher;
  render(
    <MemoryRouter>
      <MediaCard id="retry" />
    </MemoryRouter>,
  );
  expect(await screen.findByText(/temporarily offline/)).toBeInTheDocument();
  expect(await screen.findByText('Download PNG', {}, { timeout: 4500 })).toBeInTheDocument();
  expect(fetcher).toHaveBeenCalledTimes(2);
});

test('video controls only change the video default', async () => {
  global.fetch = jest.fn(() => response([profile]));
  const change = jest.fn();
  render(<MediaSettings defaults={{}} change={change} />);
  fireEvent.change(await screen.findByLabelText('Default video model'), {
    target: { value: 'wan-1.3b' },
  });
  expect(change).toHaveBeenCalledWith('video_model', 'wan-1.3b');
});

test('a completed card links both exports on the current origin', async () => {
  global.fetch = jest.fn(() =>
    response({
      kind: 'video',
      model: profile.id,
      status: 'succeeded',
      bytes: 100,
      recipe: { size: '832x480', prompt: 'Lake' },
    }),
  );
  render(
    <MemoryRouter>
      <MediaCard id="sample" />
    </MemoryRouter>,
  );
  await screen.findByText('Download MP4');
  expect(
    Array.from(document.querySelectorAll('video source'), (s) => s.getAttribute('type')),
  ).toEqual(['video/mp4', 'video/webm']);
  expect(screen.getByText('Download MP4')).toHaveAttribute(
    'href',
    '/api/v1/media/jobs/sample/file/mp4?download=true',
  );
  expect(screen.getByText('Download WEBM')).toHaveAttribute(
    'href',
    '/api/v1/media/jobs/sample/file/webm?download=true',
  );
});

test('gallery renders cards from the list response without per-card fetches', async () => {
  const jobs = [
    {
      id: 'job-1',
      kind: 'image',
      model: 'flux-klein-4b',
      status: 'succeeded',
      chat_id: 1,
      bytes: 200000,
      created: '2026-12-20T00:00:00Z',
      recipe: {
        model: 'flux-klein-4b',
        prompt: 'First mountain',
        size: '1024x1024',
        steps: 4,
        sampler: 'euler',
        seed: 1,
      },
    },
    {
      id: 'job-2',
      kind: 'video',
      model: 'wan-1.3b',
      status: 'succeeded',
      chat_id: 2,
      bytes: 500000,
      created: '2026-12-20T00:01:00Z',
      recipe: {
        model: 'wan-1.3b',
        prompt: 'Second river',
        size: '832x480',
        steps: 28,
        sampler: 'dpm++2m',
        scheduler: 'simple',
        guidance: 4,
        flow_shift: 5,
        seconds: 5,
        seed: 2,
      },
    },
  ];
  const fetcher = jest.fn(() => response(jobs));
  global.fetch = fetcher;

  render(
    <MemoryRouter>
      <MediaGallery />
    </MemoryRouter>,
  );

  expect(await screen.findByText('First mountain')).toBeInTheDocument();
  expect(screen.getByText('Second river')).toBeInTheDocument();
  expect(fetcher).toHaveBeenCalledTimes(1);
  expect(fetcher).toHaveBeenCalledWith('/api/v1/media/jobs?offset=0', { method: 'GET' });
});
