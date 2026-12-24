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
    .mockImplementationOnce(() => response({ entries: [], defaults: { loras: [] } }))
    .mockImplementationOnce(() => response({ entries: [], defaults: { loras: [] } }))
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
  fireEvent.click(screen.getByText('Advanced & LoRAs'));
  expect(screen.getByRole('dialog', { name: 'Advanced video settings' })).toBeVisible();
  fireEvent.change(screen.getByLabelText('Steps'), { target: { value: '9' } });
  fireEvent.click(await screen.findByText('Disable LoRAs'));
  expect(screen.getByText('LoRAs · Off')).toBeVisible();
  fireEvent.click(screen.getByText('Cancel'));
  expect(screen.queryByRole('dialog')).toBeNull();
  fireEvent.click(screen.getByText('Advanced & LoRAs'));
  expect(screen.getByLabelText('Steps')).toHaveValue(28);
  fireEvent.change(screen.getByLabelText('Steps'), { target: { value: '12' } });
  fireEvent.click(screen.getByText('Reset preset'));
  expect(screen.getByLabelText('Steps')).toHaveValue(28);
  fireEvent.change(screen.getByLabelText('Seed'), { target: { value: '42' } });
  expect(await screen.findByText('LoRAs · Saved defaults')).toBeVisible();
  fireEvent.click(screen.getByText('Disable LoRAs'));
  fireEvent.click(screen.getByText('Apply'));
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(prompt).toHaveValue('Waves');
  fireEvent.change(screen.getByLabelText('Seconds'), { target: { value: '3' } });
  fireEvent.click(screen.getByText('Generate video'));
  await waitFor(() => expect(done).toHaveBeenCalledWith(12));
  expect(fetcher.mock.calls[3][0]).toBe('/api/v1/media/jobs');
  expect(JSON.parse(fetcher.mock.calls[3][1].body)).toMatchObject({
    prompt: 'Waves',
    seconds: 3,
    seed: 42,
    loras: [],
    steps: 28,
    sampler: 'dpm++2m',
    guidance: 4,
    flow_shift: 5,
    model: 'wan-1.3b',
  });
  expect(fetcher).toHaveBeenCalledTimes(4);
});

test('the dialog blocks invalid strengths and submits a negative override as a number', async () => {
  const entry = { id: 'a'.repeat(64), name: 'Lake', size: 120 };
  const fetcher = jest
    .fn()
    .mockImplementationOnce(() => response([profile]))
    .mockImplementationOnce(() =>
      response({ entries: [entry], defaults: { loras: [{ id: entry.id, weight: 1 }] } }),
    )
    .mockImplementationOnce(() => response({ chat_id: 12 }));
  global.fetch = fetcher;
  Object.defineProperty(window, 'crypto', {
    configurable: true,
    value: { randomUUID: () => 'strength-request' },
  });
  const done = jest.fn();
  render(
    <MemoryRouter>
      <MediaComposer
        kind="video"
        defaults={{ video_model: profile.id }}
        chatId={null}
        done={done}
      />
    </MemoryRouter>,
  );
  fireEvent.change(await screen.findByLabelText('Generation prompt'), {
    target: { value: 'Waves' },
  });
  fireEvent.click(screen.getByText('Advanced & LoRAs'));
  const strength = await screen.findByLabelText('Lake strength');
  for (const value of ['', '-', '-0', '-0.', '2.1', 'bad']) {
    fireEvent.change(strength, { target: { value } });
    expect(screen.getByText('Apply')).toBeDisabled();
  }
  fireEvent.click(screen.getByText('Reset preset'));
  expect(strength).toHaveValue('1');
  expect(screen.getByText('Apply')).toBeEnabled();
  fireEvent.change(strength, { target: { value: '-0.5' } });
  fireEvent.click(screen.getByText('Apply'));
  fireEvent.click(screen.getByText('Generate video'));
  await waitFor(() => expect(done).toHaveBeenCalledWith(12));
  expect(JSON.parse(fetcher.mock.calls[2][1].body).loras).toEqual([{ id: entry.id, weight: -0.5 }]);
});

test.each([true, false])(
  'reopening an override requires a valid library (available %s)',
  async (available) => {
    const entry = { id: 'a'.repeat(64), name: 'Lake', size: 120 };
    global.fetch = jest
      .fn()
      .mockImplementationOnce(() => response([profile]))
      .mockImplementationOnce(() => response({ entries: [entry], defaults: { loras: [] } }))
      .mockImplementationOnce(() =>
        available
          ? response({ entries: [], defaults: { loras: [] } })
          : Promise.reject(new Error('Unavailable')),
      );
    render(
      <MemoryRouter>
        <MediaComposer
          kind="video"
          defaults={{ video_model: profile.id }}
          chatId={null}
          done={jest.fn()}
        />
      </MemoryRouter>,
    );
    fireEvent.click(await screen.findByText('Advanced & LoRAs'));
    fireEvent.click(await screen.findByLabelText('Lake'));
    fireEvent.click(screen.getByText('Apply'));
    fireEvent.click(screen.getByText('Advanced & LoRAs'));
    expect(screen.getByText('Apply')).toBeDisabled();
    const remove = available
      ? await screen.findByRole('button', { name: 'Remove missing LoRA aaaaaaaa' })
      : screen.getByText('Disable LoRAs');
    await screen.findByRole('alert');
    expect(screen.getByText('Apply')).toBeDisabled();
    fireEvent.click(remove);
    expect(screen.getByText('LoRAs · Off')).toBeVisible();
    expect(screen.getByText('Apply')).toBeEnabled();
    fireEvent.click(screen.getByText('Apply'));
    expect(screen.queryByRole('dialog')).toBeNull();
  },
);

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

test('a private stack is not shown as off or silently dropped on repeat', async () => {
  global.fetch = jest.fn(() =>
    response({
      kind: 'video',
      model: profile.id,
      status: 'succeeded',
      private_loras: true,
      bytes: 100,
      recipe: { size: '832x480', prompt: 'Lake' },
    }),
  );
  render(
    <MemoryRouter>
      <MediaCard id="private" />
    </MemoryRouter>,
  );
  await screen.findByText(/repeat on the generating device/);
  expect(screen.queryByText(/Repeat same seed/)).toBeNull();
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

test('gallery shows LoRA stacks from the list response and repeats them without extra polls', async () => {
  const loraId = 'a'.repeat(64);
  const base = {
    kind: 'video',
    model: 'wan-1.3b',
    status: 'succeeded',
    bytes: 500000,
    created: '2026-12-20T00:01:00Z',
  };
  const recipe = {
    model: 'wan-1.3b',
    size: '832x480',
    steps: 28,
    sampler: 'dpm++2m',
    scheduler: 'simple',
    guidance: 4,
    flow_shift: 5,
    seconds: 5,
    seed: 2,
  };
  const jobs = [
    {
      ...base,
      id: 'styled',
      chat_id: 1,
      recipe: { ...recipe, prompt: 'Styled river', loras: [{ id: loraId, weight: 0.5 }] },
      lora_names: { [loraId]: 'Watercolor' },
    },
    {
      ...base,
      id: 'private',
      chat_id: 2,
      recipe: { ...recipe, prompt: 'Private river' },
      private_loras: true,
    },
  ];
  const fetcher = jest.fn((url: string, init?: RequestInit) =>
    init?.method === 'POST' ? response({ id: 'next' }) : response(jobs),
  );
  global.fetch = fetcher as unknown as typeof fetch;

  render(
    <MemoryRouter>
      <MediaGallery />
    </MemoryRouter>,
  );

  expect(await screen.findByText(/Watercolor × 0.5/)).toBeInTheDocument();
  expect(screen.getByText(/repeat on the generating device/)).toBeInTheDocument();
  const repeats = screen.getAllByText(/Repeat same seed/);
  expect(repeats).toHaveLength(1);
  fireEvent.click(repeats[0]);
  await screen.findByText(/New generation queued/);
  const posts = fetcher.mock.calls.filter(([, init]) => init?.method === 'POST');
  expect(posts).toHaveLength(1);
  expect(JSON.parse(String(posts[0][1]?.body)).loras).toEqual([{ id: loraId, weight: 0.5 }]);
  expect(fetcher.mock.calls.every(([url]) => !String(url).startsWith('/api/v1/media/jobs/'))).toBe(
    true,
  );
});
