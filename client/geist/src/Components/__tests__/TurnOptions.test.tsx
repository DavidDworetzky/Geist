import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import TurnOptions from '../TurnOptions';

const original = global.fetch;
const change = (label: string, value: string) => {
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
};

afterEach(() => { global.fetch = original; });

test('limits the next request to the selected accounts, tool names and recipients', async () => {
  const onChange = jest.fn();
  global.fetch = jest.fn(async () => ({
    ok: true, json: async () => [
      { name: 'Mail', mcp_server_id: 4, account_label: 'Research', enabled: true },
      { name: 'Other', mcp_server_id: 5, enabled: false },
      { name: 'Files', mcp_server_id: 7, enabled: true },
    ],
  } as Response));
  render(<TurnOptions disabled={false} onChange={onChange} />);
  fireEvent.click(screen.getByText('Run options'));
  fireEvent.click(screen.getByText(/Limit tools/));
  expect(global.fetch).not.toHaveBeenCalled();
  change('Connected accounts', 'selected');
  expect(await screen.findByLabelText('Mail · Research')).toBeInTheDocument();
  expect(screen.queryByLabelText('Other')).toBeNull();
  fireEvent.click(screen.getByText('Apply to next turn'));
  expect(await screen.findByRole('alert')).toHaveTextContent('Select between');
  fireEvent.click(screen.getByLabelText('Mail · Research'));
  change('Allowed tool names', 'mail.search, mail.search,mail.send');
  change('External writes', 'selected');
  change('Allowed email addresses', 'missing');
  fireEvent.click(screen.getByText('Apply to next turn'));
  expect(screen.getByRole('alert')).toHaveTextContent('email addresses');
  expect(onChange).not.toHaveBeenCalled();
  change('Allowed email addresses', 'Staff@Example.test, team@example.test');
  fireEvent.click(screen.getByText('Apply to next turn'));
  expect(onChange).toHaveBeenCalledWith({
    profile: 'workspace',
    allowed_accounts: [4],
    allowed_recipients: ['staff@example.test', 'team@example.test'],
    allowed_tools: ['mail.search', 'mail.send'],
  });
  expect(global.fetch).toHaveBeenCalledTimes(1);
});

test('a blocked scope is preserved as an empty allow list without account discovery', () => {
  const onChange = jest.fn();
  global.fetch = jest.fn();
  render(<TurnOptions disabled={false} value={{ profile: 'workspace', allowed_accounts: [],
    allowed_recipients: [] }} onChange={onChange} />);
  fireEvent.click(screen.getByText(/Custom limits/));
  fireEvent.click(screen.getByText('Apply to next turn'));
  expect(onChange).toHaveBeenCalledWith({ profile: 'workspace', allowed_accounts: [], allowed_recipients: [] });
  expect(global.fetch).not.toHaveBeenCalled();
});

test('account lookup failures cannot silently widen a requested scope', async () => {
  const onChange = jest.fn();
  global.fetch = jest.fn().mockRejectedValue(new Error('offline'));
  render(<TurnOptions disabled={false} value={{ profile: 'read_only',
    allowed_accounts: [9] }} onChange={onChange} />);
  fireEvent.click(screen.getByText(/Read only/));
  expect(await screen.findByText(/Could not load connected accounts/)).toBeInTheDocument();
  fireEvent.click(screen.getByText('Apply to next turn'));
  expect(onChange).not.toHaveBeenCalled();
  change('Tool access', 'no_tools');
  fireEvent.click(screen.getByText('Apply to next turn'));
  expect(onChange).toHaveBeenCalledWith({ profile: 'no_tools' });
});
