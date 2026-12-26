import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import Agents from './Agents';
import { initialSelection, installProfileScope, profileFetch, profileUrl, personal } from './agentProfiles';
import ProfileSwitcher, { Profiles } from './Components/ProfileSwitcher';

const key = 'a'.repeat(32);
const work = { name: 'Research', key };
const activity = new URL('http://localhost/activity/reference');

it('accepts only one well-formed selection, overriding an old tab on a notification', () => {
  expect(initialSelection(activity, null)).toBe('default');
  expect(initialSelection(activity, key)).toBe(key);
  expect(initialSelection(new URL('?agentProfile=default', activity), key)).toBe('default');
  expect(() => initialSelection(new URL('?agentProfile=&agentProfile=default', activity), key)).toThrow();
  expect(() => initialSelection(activity, '2')).toThrow();
});

it('settles the root path before profile verification so a tray navigation wins', async () => {
  const previous = window.fetch;
  const original = window.location.href;
  const storage = 'geist.localProfile.v1';
  const saved = sessionStorage.getItem(storage);
  window.fetch = jest.fn().mockResolvedValue({
    ok: true, json: async () => ({ active: personal.key, profiles: [personal] }),
  });
  try {
    window.history.replaceState(null, '', '/?agentProfile=default');
    const verification = installProfileScope();
    expect(window.location.pathname).toBe('/chat');
    expect(window.location.search).toBe('');
    window.history.pushState(null, '', '/activity');
    await verification;
    expect(window.location.pathname).toBe('/activity');
  } finally {
    window.history.replaceState(null, '', original);
    if (saved === null) sessionStorage.removeItem(storage);
    else sessionStorage.setItem(storage, saved);
    window.fetch = previous;
  }
});

it('carries profile identity on local API and media requests only', async () => {
  const fetcher = jest.fn().mockResolvedValue({ ok: true });
  const request = profileFetch(fetcher, key);
  await request('/api/v1/skills/', { method: 'POST', headers: { Accept: 'application/json' } });
  const init = fetcher.mock.calls[0][1];
  expect(init.headers.get('X-Geist-Profile')).toBe(key);
  expect(init.headers.get('Accept')).toBe('application/json');
  expect(init.method).toBe('POST');
  for (const path of ['/branding.json', 'https://example.org/agent/tools', '/api/v1/internal/memory-sync/status']) {
    await request(path);
    expect(fetcher).toHaveBeenLastCalledWith(path, undefined);
    expect(profileUrl(path, key)).toBe(path);
  }
  expect(profileUrl('/api/v1/voice/stream?rate=16000', key)).toBe('/api/v1/voice/stream?rate=16000&__geist_profile=' + key);
  expect(profileUrl('/agent/chat_sessions/1/images/a', key)).toContain('__geist_profile=' + key);
});

it('shows the active profile and makes duplicate names actionable', async () => {
  const previous = global.fetch;
  global.fetch = jest.fn().mockResolvedValue({ ok: false, json: async () => ({ detail: 'That profile name is already in use.' }) });
  try {
    render(<MemoryRouter><Profiles.Provider value={[personal, work]}>
      <ProfileSwitcher /><Agents />
    </Profiles.Provider></MemoryRouter>);
    expect(screen.getByRole('combobox', { name: 'Active local agent' })).toHaveValue('default');
    expect(screen.getByRole('button', { name: 'Open Research' })).toBeVisible();
    fireEvent.change(screen.getByLabelText('New agent name'), { target: { value: 'Research' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create and switch' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('already in use');
  } finally {
    global.fetch = previous;
  }
});
