import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import LiveCallPanel, { TOOL_ARGUMENT_PREVIEW_CHARS } from '../LiveCallPanel';
import { ToolCallResult } from '../../chatTypes';

function toolCall(overrides: Partial<ToolCallResult> = {}): ToolCallResult {
  return {
    id: 'call-1',
    name: 'send_email',
    arguments: { to: 'alice@example.com', subject: 'Hi' },
    status: 'awaiting_approval',
    ...overrides,
  } as ToolCallResult;
}

function renderPanel(call: ToolCallResult, onToolApproval = jest.fn().mockResolvedValue(undefined)) {
  render(
    <LiveCallPanel
      active
      status=""
      audioLevel={0}
      userText=""
      assistantText=""
      runId="run-1"
      toolCalls={[call]}
      onToolApproval={onToolApproval}
    />,
  );
  return onToolApproval;
}

it('shows tool arguments, expanded, before the user approves', () => {
  renderPanel(toolCall());
  const details = screen.getByLabelText('send_email arguments');
  expect(details).toHaveAttribute('open');
  expect(details).toHaveTextContent('alice@example.com');
  expect(details).toHaveTextContent('"subject": "Hi"');
});

it('renders markup inside arguments as inert text', () => {
  const { container } = render(
    <LiveCallPanel
      active
      status=""
      audioLevel={0}
      userText=""
      assistantText=""
      runId="run-1"
      toolCalls={[toolCall({ arguments: { path: '<img src=x onerror=alert(1)>' } })]}
      onToolApproval={jest.fn()}
    />,
  );
  expect(container.querySelector('img')).toBeNull();
  expect(screen.getByLabelText('send_email arguments')).toHaveTextContent('<img src=x onerror=alert(1)>');
});

it('truncates long arguments behind an explicit expand control', () => {
  const body = 'x'.repeat(TOOL_ARGUMENT_PREVIEW_CHARS * 2);
  renderPanel(toolCall({ arguments: { body } }));
  const details = screen.getByLabelText('send_email arguments');
  expect(details.textContent).not.toContain(body);
  expect(details).toHaveTextContent('…');

  fireEvent.click(screen.getByRole('button', { name: /Show all/ }));
  expect(details.textContent).toContain(body);
  fireEvent.click(screen.getByRole('button', { name: 'Show less' }));
  expect(details.textContent).not.toContain(body);
});

it('collapses arguments once the call no longer needs approval', () => {
  renderPanel(toolCall({ status: 'succeeded' }));
  expect(screen.getByLabelText('send_email arguments')).not.toHaveAttribute('open');
});

it('surfaces approval failures instead of dropping them', async () => {
  const onToolApproval = renderPanel(
    toolCall(),
    jest.fn().mockRejectedValue(new Error('Approval expired')),
  );
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }));
  });
  expect(onToolApproval).toHaveBeenCalledWith('run-1', 'call-1', 'approve');
  expect(await screen.findByRole('alert')).toHaveTextContent('Could not submit tool approval. Approval expired');
});

it('disables the decision buttons while an approval is in flight', async () => {
  let resolve: () => void = () => undefined;
  const onToolApproval = jest.fn(() => new Promise<void>(done => { resolve = done; }));
  renderPanel(toolCall(), onToolApproval);

  fireEvent.click(screen.getByRole('button', { name: 'Deny' }));
  expect(screen.getByRole('button', { name: 'Approve' })).toBeDisabled();
  expect(screen.getByRole('button', { name: 'Deny' })).toBeDisabled();
  fireEvent.click(screen.getByRole('button', { name: 'Approve' }));
  expect(onToolApproval).toHaveBeenCalledTimes(1);

  await act(async () => resolve());
  await waitFor(() => expect(screen.getByRole('button', { name: 'Approve' })).toBeEnabled());
});
