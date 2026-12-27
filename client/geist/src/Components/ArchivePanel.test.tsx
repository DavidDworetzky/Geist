import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { switchProfile } from '../agentProfiles';
import ArchivePanel from './ArchivePanel';

jest.mock('../agentProfiles', () => ({ switchProfile: jest.fn() }));
const original = global.fetch;
const create = URL.createObjectURL;
const revoke = URL.revokeObjectURL;
const api = '/api/v1/agent-archives/';
const choices = {
  chats: [{ id: 11, created_at: null, private: true, local_only: true }],
  skills: [{ id: 'abc', name: 'Checklist', versions: 3 }],
  routines: [{ id: 9, name: 'Weekly', skill: 'abc', predecessor: null }],
  more: false, privacy_mode: 'local_only',
};
const preview = {
  ...choices, receipt: 'approved', settings: null, omitted: 2,
  chats: [{ ...choices.chats[0], turns: 12 }],
  routines: [{ name: 'Weekly', skill: 1, predecessor: null, page: null }],
};
const reply = (data: unknown, ok = true) => Promise.resolve({
  ok, json: async () => data, blob: async () => new Blob([JSON.stringify(data)]),
} as Response);

afterEach(() => {
  global.fetch = original;
  URL.createObjectURL = create;
  URL.revokeObjectURL = revoke;
  jest.restoreAllMocks();
  jest.clearAllMocks();
});

test('only explicit selections are exported after reviewing linked skills and plaintext warning', async () => {
  URL.createObjectURL = jest.fn(() => 'blob:local');
  URL.revokeObjectURL = jest.fn();
  const clicked = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  jest.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
  const fetcher = jest.fn((url: RequestInfo | URL, _init?: RequestInit) =>
    reply(String(url).endsWith('/export') ? { format: 'geist-agent-v1' } : choices));
  global.fetch = fetcher;
  render(<ArchivePanel />);
  expect(await screen.findByText('Download backup (0)')).toBeDisabled();
  fireEvent.click(screen.getByRole('checkbox', { name: /Weekly/ }));
  expect(screen.getByRole('alert')).toHaveTextContent('Select the required skills');
  expect(screen.getByText('Download backup (1)')).toBeDisabled();
  fireEvent.click(screen.getByRole('checkbox', { name: /^Checklist/ }));
  fireEvent.click(screen.getByText('Download backup (2)'));
  expect(fetcher).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByText('Download backup (2)'));
  await screen.findByText(/Download requested/);
  expect(clicked).toHaveBeenCalledTimes(1);
  expect(URL.createObjectURL).toHaveBeenCalledWith(expect.any(Blob));
  await waitFor(() => expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:local'));
  expect(fetcher).toHaveBeenLastCalledWith(api + 'export', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ chats: [], skills: ['abc'], routines: [9], settings: false }),
  }));
});

function choose(file: File) {
  fireEvent.change(screen.getByLabelText('Backup file'), { target: { files: [file] } });
}

test('a fresh profile requires a preview, name and explicit restore with reconnect guidance', async () => {
  const fetcher = jest.fn((url: RequestInfo | URL, _init?: RequestInit) => {
    if (String(url).endsWith('/preview')) return reply(preview);
    if (String(url).endsWith('/restore')) return reply({ key: 'new-key', name: 'Restored' });
    return reply(choices);
  });
  global.fetch = fetcher;
  render(<ArchivePanel />);
  fireEvent.click(screen.getByText('Restore'));
  expect(screen.getByText('Preview backup')).toBeDisabled();
  const file = new File(['{"format":"geist-agent-v1"}'], 'profile.json');
  choose(file);
  fireEvent.click(screen.getByText('Preview backup'));
  expect(await screen.findByText('1 routine · Paused for review')).toBeInTheDocument();
  expect(fetcher).toHaveBeenLastCalledWith(api + 'preview', expect.objectContaining({ body: file }));
  expect(screen.getByText(/2 sensitive messages/)).toBeInTheDocument();
  expect(screen.getByText('Restore into new profile')).toBeDisabled();
  fireEvent.change(screen.getByLabelText('New profile name'), { target: { value: 'Restored' } });
  fireEvent.click(screen.getByText('Restore into new profile'));
  await screen.findByText('Restored to Restored');
  expect(switchProfile).not.toHaveBeenCalled();
  const submitted = fetcher.mock.calls.find(([url]) => url === api + 'restore')?.[1]?.body as Blob;
  const reader = new FileReader();
  const payload = new Promise<string>(resolve => { reader.onload = () => resolve(String(reader.result)); });
  reader.readAsText(submitted);
  expect(JSON.parse(await payload)).toEqual({
    archive: { format: 'geist-agent-v1' }, receipt: 'approved', name: 'Restored', confirmed: true,
  });
  fireEvent.click(screen.getByText('Reconnect accounts'));
  expect(switchProfile).toHaveBeenCalledWith('new-key', '/settings');
});

test('changing files drops the reviewed data and oversized files never reach the service', async () => {
  const fetcher = jest.fn((url: RequestInfo | URL) => reply(String(url).endsWith('preview') ? preview : choices));
  global.fetch = fetcher;
  render(<ArchivePanel />);
  fireEvent.click(screen.getByText('Restore'));
  choose(new File(['{}'], 'one.json'));
  fireEvent.click(screen.getByText('Preview backup'));
  await screen.findByText('Restore preview');
  choose(new File([new Uint8Array(4 * 1024 * 1024 + 1)], 'two.json'));
  expect(screen.getByRole('alert')).toHaveTextContent('4 MiB');
  expect(screen.queryByText('Restore into new profile')).not.toBeInTheDocument();
  expect(screen.getByText('Preview backup')).toBeDisabled();
  expect(fetcher).toHaveBeenCalledTimes(2);
});

test('restore errors require a new preview before retry', async () => {
  global.fetch = jest.fn(url => {
    if (String(url).endsWith('/restore')) return reply({ detail: 'Name unavailable.' }, false);
    return reply(String(url).endsWith('/preview') ? preview : choices);
  });
  render(<ArchivePanel />);
  fireEvent.click(screen.getByText('Restore'));
  choose(new File(['{}'], 'sample.json'));
  fireEvent.click(screen.getByText('Preview backup'));
  await screen.findByText('Restore preview');
  fireEvent.change(screen.getByLabelText('New profile name'), { target: { value: 'Taken' } });
  fireEvent.click(screen.getByText('Restore into new profile'));
  expect(await screen.findByRole('alert')).toHaveTextContent('Name unavailable');
  await waitFor(() => expect(screen.queryByText('Restore into new profile')).not.toBeInTheDocument());
  expect(screen.getByText('Preview backup')).toBeEnabled();
});
