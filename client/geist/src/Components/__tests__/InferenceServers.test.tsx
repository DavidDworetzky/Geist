import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import InferenceServers from '../InferenceServers';

jest.mock('../../Hooks/useUserSettings', () => () => ({ updateSettings: jest.fn() }));

const fingerprint = 'a'.repeat(64);
const originalFetch = global.fetch;
afterEach(() => { global.fetch = originalFetch; });

test('requires fingerprint inspection and host approval before remote selection', async () => {
  const responses: Record<string, unknown> = {
    interfaces: ['127.0.0.1', '192.168.1.2'],
    artifacts: { artifacts: [] },
    status: { state: 'normal' },
    nearby: [{ name: 'Workstation', host: '192.168.1.5', port: 8443 }],
    inspect: { fingerprint },
    pair: { status: 'pending', code: '123456789abc' },
  };
  const fetchMock = jest.fn(async (url: string) => ({
    ok: true, json: async () => responses[url.split('/').pop() || ''],
  }));
  global.fetch = fetchMock as unknown as typeof fetch;
  render(<InferenceServers />);
  fireEvent.click(screen.getByText('Inference servers'));
  await waitFor(() => expect(screen.getByLabelText('Network interface')).toHaveValue('192.168.1.2'));
  expect(screen.getByText('Start hosting')).toBeDisabled();
  fireEvent.click(screen.getByText('Find servers'));
  fireEvent.click(await screen.findByRole('button', { name: /Workstation/ }));
  expect(screen.queryByText('Confirm pairing')).toBeNull();
  fireEvent.click(screen.getByText('Inspect host'));
  expect(await screen.findByText(fingerprint)).toBeVisible();
  fireEvent.click(screen.getByText('Confirm pairing'));
  expect(await screen.findByText(/Approve client code 123456789abc/)).toBeVisible();
  expect(fetchMock).toHaveBeenCalledWith('/api/v1/inference-hosts/pair', expect.objectContaining({
    body: JSON.stringify({ host: '192.168.1.5', port: 8443, fingerprint }),
  }));
  fireEvent.change(screen.getByLabelText('Host address'), { target: { value: '192.168.1.6' } });
  expect(screen.queryByText('Confirm pairing')).toBeNull();
});
