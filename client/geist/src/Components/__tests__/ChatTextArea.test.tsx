import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import ChatTextArea from '../ChatTextArea';
import { ChatPair } from '../../chatTypes';

describe('ChatTextArea loading state', () => {
  it('retains partial replies without an inline memory-failure panel', () => {
    render(<ChatTextArea chatHistory={[{
      user: 'Hello', ai: 'Partial reply', status: 'failed',
      model_load: {
        model_id: 'test/model', state: 'failed', detail: 'Not enough shared memory',
        error_code: 'unified_memory', started_at: null, updated_at: '2026-09-12T00:00:00Z',
      },
    }]} />);
    expect(screen.getByText('Partial reply')).toBeInTheDocument();
    expect(screen.queryByRole('status', { name: 'Model loading status' })).not.toBeInTheDocument();
    expect(screen.queryByText('Not enough shared memory')).not.toBeInTheDocument();
  });

  it('shows the Geist loading indicator while chat is loading', () => {
    render(<ChatTextArea chatHistory={[]} isLoading />);

    expect(screen.getByRole('status', { name: 'Geist is responding' })).toBeInTheDocument();
    expect(screen.queryByText('Chat with Geist')).not.toBeInTheDocument();
  });

  it('hides the Geist loading indicator when chat is idle', () => {
    render(<ChatTextArea chatHistory={[]} isLoading={false} />);
    expect(screen.getByText('Chat with Geist')).toBeInTheDocument();

    expect(screen.queryByRole('status', { name: 'Geist is responding' })).not.toBeInTheDocument();
  });

  it('shows the selected model lifecycle while weights are loading', () => {
    render(<ChatTextArea chatHistory={[{
      user: 'Hello',
      ai: '',
      status: 'model_loading',
      model_load: {
        model_id: 'meta-llama/Meta-Llama-3.1-8B-Instruct',
        state: 'loading',
        detail: 'Downloading or loading model files from the Hugging Face cache.',
        started_at: '2026-07-26T00:00:00Z',
        updated_at: '2026-07-26T00:00:01Z',
      },
    }]} isLoading />);

    expect(screen.getByRole('status', { name: 'Model loading status' })).toHaveTextContent(
      'meta-llama/Meta-Llama-3.1-8B-Instruct',
    );
    expect(screen.getByRole('status', { name: 'Model loading status' })).toHaveTextContent(
      'Downloading or loading model files from the Hugging Face cache.',
    );
    expect(screen.queryByText('Turn status: model loading')).not.toBeInTheDocument();
  });

  it('does not claim an unloaded model is actively loading', () => {
    render(<ChatTextArea chatHistory={[{
      user: 'Hello',
      ai: '',
      status: 'connecting',
      model_load: {
        model_id: 'meta-llama/Meta-Llama-3.1-8B-Instruct',
        state: 'unloaded',
        detail: 'Model is not loaded in this backend process.',
        started_at: null,
        updated_at: '2026-07-26T00:00:01Z',
      },
    }]} isLoading />);

    expect(screen.queryByRole('status', { name: 'Model loading status' })).not.toBeInTheDocument();
    expect(screen.queryByText('Model is not loaded in this backend process.'))
      .not.toBeInTheDocument();
    expect(screen.getByText('Turn status: connecting')).toBeInTheDocument();
  });
});

describe('ChatTextArea tool activity', () => {
  it('renders live status, arguments, approval readiness, failures, and artifacts', () => {
    const turn: ChatPair = {
      run_id: 'run_1',
      user: 'Research the framework',
      ai: 'Working on it',
      status: 'awaiting_approval',
      tool_calls: [
        {
          id: 'call_approval',
          name: 'filesystem.write',
          arguments: { filename: 'notes.md', content: 'pi framework' },
          status: 'awaiting_approval',
          requires_approval: true,
        },
        {
          id: 'call_running',
          name: 'search',
          arguments: { query: 'pi framework' },
          status: 'running',
        },
        {
          id: 'call_failed',
          name: 'fetch',
          arguments: { url: 'https://example.com' },
          status: 'failed',
          error: 'Request failed',
        },
      ],
      artifacts: [
        {
          id: 'image_1',
          kind: 'image',
          mime_type: 'image/png',
          filename: 'preview.png',
          sha256: 'image-hash',
          data_base64: 'aW1hZ2U=',
        },
        {
          id: 'text_1',
          kind: 'text',
          mime_type: 'text/plain',
          filename: 'notes.txt',
          sha256: 'text-hash',
          url: 'https://example.com/notes.txt',
        },
      ],
    };

    render(<ChatTextArea chatHistory={[turn]} />);

    expect(screen.getByText('Turn status: awaiting approval')).toBeInTheDocument();
    expect(screen.getByTestId('tool-call-call_approval')).toHaveTextContent(
      'filesystem.write (awaiting approval)',
    );
    expect(screen.getByText('Approval required')).toBeInTheDocument();
    expect(screen.getByLabelText('filesystem.write arguments')).toHaveAttribute('open');
    expect(screen.getByTestId('tool-call-call_approval')).toHaveTextContent('pi framework');
    expect(screen.getByTestId('tool-call-call_running')).toHaveTextContent('search (running)');
    expect(screen.getByTestId('tool-call-call_failed')).toHaveTextContent('Request failed');

    expect(screen.getByRole('img', { name: 'preview.png' })).toHaveAttribute(
      'src',
      'data:image/png;base64,aW1hZ2U=',
    );
    expect(screen.getByRole('link', { name: 'notes.txt' })).toHaveAttribute(
      'href',
      'https://example.com/notes.txt',
    );
  });

  it('reveals blocked content through the user-only security endpoint', async () => {
    const originalFetch = global.fetch;
    global.fetch = jest.fn(() => Promise.resolve({
      ok: true,
      status: 200,
      json: () => Promise.resolve({ content: 'Original email body' }),
    } as Response)) as typeof fetch;
    try {
      render(<ChatTextArea chatHistory={[{
        run_id: 'run_blocked',
        user: 'Read it',
        ai: '',
        tool_calls: [{
          id: 'call_blocked',
          name: 'mcp.mail.read',
          arguments: {},
          status: 'failed',
          error: 'block',
          blocked_content_id: 'blocked_123',
        }],
      }]} />);

      fireEvent.click(screen.getByText('Reveal blocked original'));

      expect(await screen.findByText('Original email body')).toBeInTheDocument();
      expect(global.fetch).toHaveBeenCalledWith('/api/v1/security/blocked/blocked_123');
    } finally {
      global.fetch = originalFetch;
    }
  });

  it('explains when blocked content is no longer available after 404', async () => {
    const originalFetch = global.fetch;
    global.fetch = jest.fn(() => Promise.resolve({
      ok: false,
      status: 404,
      json: () => Promise.resolve({ detail: 'Blocked content not found' }),
    } as Response)) as typeof fetch;
    try {
      render(<ChatTextArea chatHistory={[{
        run_id: 'run_blocked_404',
        user: 'Read it',
        ai: '',
        tool_calls: [{
          id: 'call_blocked_404',
          name: 'mcp.mail.read',
          arguments: {},
          status: 'failed',
          error: 'block',
          blocked_content_id: 'blocked_expired',
        }],
      }]} />);

      fireEvent.click(screen.getByText('Reveal blocked original'));

      expect(await screen.findByText(/no longer available/i)).toBeInTheDocument();
    } finally {
      global.fetch = originalFetch;
    }
  });
});

describe('ChatTextArea agentic progress', () => {
  it('renders actual plan progress, task status, and evidence independently of model calls', () => {
    render(<ChatTextArea chatHistory={[{
      run_id: 'run_agentic',
      user: 'Build a feature',
      ai: 'Done',
      orchestration: {
        agentic_mode: true,
        goal_status: 'active',
        turns_used: 2,
        max_turns: 48,
        tasks: [{
          id: 'task-1',
          title: 'Implement the UI',
          acceptance_criteria: ['UI test passes'],
          status: 'completed',
          evidence: 'UI test passes',
        }, {
          id: 'task-2',
          title: 'Verify the UI',
          acceptance_criteria: [],
          status: 'in_progress',
        }, {
          id: 'task-3',
          title: 'Publish a preview',
          acceptance_criteria: [],
          status: 'skipped',
          skip_reason: 'Preview not requested',
        }],
      },
    }]} />);

    const progress = screen.getByRole('region', { name: 'Agentic progress' });
    expect(progress).toHaveTextContent('Agentic plan');
    expect(progress).toHaveTextContent('active');
    expect(progress).toHaveTextContent('Steps 1/3 completed');
    expect(progress).not.toHaveTextContent('Model calls');
    expect(progress).toHaveTextContent('Implement the UI');
    expect(progress).toHaveTextContent('UI test passes');
  });
});

describe('ChatTextArea approval decisions', () => {
  it('shows steering without goal state, including reloaded history', () => {
    render(<ChatTextArea chatHistory={[{
      user: 'Initial request', ai: 'Updated answer',
      instructions: [{ id: 'one', text: 'Use local only', status: 'applied' }],
    }]} />);
    expect(screen.getByText('Your instruction (applied): Use local only')).toBeInTheDocument();
    expect(screen.queryByRole('region', { name: 'Agentic progress' })).not.toBeInTheDocument();
  });
  const awaitingTurn = (): ChatPair => ({
    run_id: 'run_9',
    user: 'Write the file',
    ai: '',
    status: 'awaiting_approval',
    tool_calls: [
      {
        id: 'call_gated',
        can_grant: true,
        name: 'workspace.write_markdown',
        arguments: { path: 'notes.md' },
        status: 'awaiting_approval',
        requires_approval: true,
      },
    ],
  });

  it('offers the four decision tiers and reports the choice', () => {
    const onToolApproval = jest.fn();
    render(<ChatTextArea chatHistory={[awaitingTurn()]} onToolApproval={onToolApproval} />);

    const group = screen.getByRole('group', { name: 'Approve workspace.write_markdown' });
    expect(group).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Allow for this chat' }));
    expect(onToolApproval).toHaveBeenCalledWith('run_9', 'call_gated', 'session');

    // Buttons disable after a decision to prevent double submission.
    expect(screen.getByRole('button', { name: 'Deny' })).toBeDisabled();
  });

  it('renders no decision buttons without a handler', () => {
    render(<ChatTextArea chatHistory={[awaitingTurn()]} />);
    expect(screen.queryByRole('button', { name: 'Approve once' })).not.toBeInTheDocument();
  });

  it('does not offer standing grants for invocation-only tools', () => {
    const turn = awaitingTurn();
    turn.tool_calls![0].can_grant = false;
    render(<ChatTextArea chatHistory={[turn]} onToolApproval={jest.fn()} />);
    expect(screen.getByRole('button', { name: 'Approve once' })).toBeEnabled();
    expect(screen.queryByRole('button', { name: 'Always allow' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Allow for this chat' })).not.toBeInTheDocument();
  });

  it('restores controls and reports a failed submission so it can be retried', async () => {
    const onToolApproval = jest.fn().mockRejectedValueOnce(new Error('network')).mockResolvedValueOnce(undefined);
    render(<ChatTextArea chatHistory={[awaitingTurn()]} onToolApproval={onToolApproval} />);
    fireEvent.click(screen.getByRole('button', { name: 'Approve once' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Please retry');
    await waitFor(() => expect(screen.getByRole('button', { name: 'Approve once' })).toBeEnabled());
    fireEvent.click(screen.getByRole('button', { name: 'Approve once' }));
    expect(onToolApproval).toHaveBeenCalledTimes(2);
  });

  it('keeps an expired approval disabled instead of inviting an impossible retry', async () => {
    const error = new Error('Expired');
    error.name = 'ApprovalUnavailable';
    render(<ChatTextArea chatHistory={[awaitingTurn()]} onToolApproval={jest.fn().mockRejectedValue(error)} />);
    fireEvent.click(screen.getByRole('button', { name: 'Approve once' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('no longer available');
    expect(screen.getByRole('button', { name: 'Approve once' })).toBeDisabled();
  });

  it('retains approve and deny when the server rejects a standing grant', async () => {
    const error = new Error('Standing grant unavailable');
    error.name = 'ApprovalDecisionRejected';
    const approve = jest.fn().mockRejectedValueOnce(error).mockResolvedValueOnce(undefined);
    render(<ChatTextArea chatHistory={[awaitingTurn()]} onToolApproval={approve} />);
    fireEvent.click(screen.getByRole('button', { name: 'Always allow' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Choose Approve once or Deny');
    expect(screen.queryByRole('button', { name: 'Always allow' })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Approve once' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Deny' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Approve once' }));
    expect(approve).toHaveBeenCalledTimes(2);
  });
});


it('does not render a completed turn again when only streaming text changes', () => {
  const content = jest.fn(() => 'completed answer');
  const completed = { user: 'old question', get ai() { return content(); }, run_id: 'old' };
  const { rerender } = render(<ChatTextArea chatHistory={[completed, { user: 'new', ai: 'a', run_id: 'new' }]} />);
  content.mockClear();
  rerender(<ChatTextArea chatHistory={[completed, { user: 'new', ai: 'ab', run_id: 'new' }]} />);
  expect(screen.getByText('ab')).toBeInTheDocument();
  expect(content).not.toHaveBeenCalled();
});


it('renders readable orchestration task markers', () => {
  render(<ChatTextArea chatHistory={[{ user: 'plan', ai: '', orchestration: {
    agentic_mode: true,
    tasks: [{ id: 'done', title: 'Done', acceptance_criteria: ['done'], status: 'completed' }, { id: 'todo', title: 'Todo', acceptance_criteria: ['todo'], status: 'pending' }],
  } }]} />);
  expect(screen.getByText('\u2713')).toBeInTheDocument();
  expect(screen.getByText('\u25cb')).toBeInTheDocument();
  expect(screen.getByText('Steps 1/2 completed')).toBeInTheDocument();
});

it('omits the agentic plan card for direct responses with no plan steps', () => {
  render(<ChatTextArea chatHistory={[{ user: 'write a haiku', ai: 'Leaves drift down', orchestration: {
    agentic_mode: true,
    goal_status: 'complete',
    tasks: [],
  } }]} />);
  expect(screen.getByText('Leaves drift down')).toBeInTheDocument();
  expect(screen.queryByRole('region', { name: 'Agentic progress' })).not.toBeInTheDocument();
});

it('still shows the agentic progress card when a zero-task goal needs attention', () => {
  render(<ChatTextArea chatHistory={[{ user: 'deploy', ai: '', orchestration: {
    agentic_mode: true,
    goal_status: 'waiting_for_user',
    tasks: [],
  } }]} />);
  const progress = screen.getByRole('region', { name: 'Agentic progress' });
  expect(progress).toHaveTextContent('waiting for user');
  expect(progress).not.toHaveTextContent('Steps 0/0');
});

describe('ChatTextArea unified diff cards and revert', () => {
  it('renders a unified diff card instead of raw JSON for file edits and triggers revert', async () => {
    const onRevertToolCall = jest.fn().mockResolvedValue(undefined);
    render(
      <ChatTextArea
        chatHistory={[
          {
            run_id: 'run_diff_1',
            user: 'Update app.py',
            ai: 'Updated app.py',
            tool_calls: [
              {
                id: 'call_edit_1',
                name: 'workspace.edit_file',
                arguments: { path: 'src/app.py', old_text: 'x = 1', new_text: 'x = 2' },
                status: 'succeeded',
                result_summary: 'Edited src/app.py (1 replacement(s))',
                preview: {
                  path: 'src/app.py',
                  before_sha256: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
                  after_sha256: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                  diff: '--- a/src/app.py\n+++ b/src/app.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 2',
                  revertible: true,
                },
              },
            ],
          },
        ]}
        onRevertToolCall={onRevertToolCall}
      />,
    );

    const diffCard = screen.getByTestId('tool-diff-call_edit_1');
    expect(diffCard).toHaveTextContent('src/app.py');
    expect(diffCard).toHaveTextContent('-x = 1');
    expect(diffCard).toHaveTextContent('+x = 2');
    expect(diffCard).toHaveTextContent('pre aaaaaaaa');

    const revertButton = screen.getByRole('button', { name: 'Revert edit' });
    fireEvent.click(revertButton);
    expect(onRevertToolCall).toHaveBeenCalledWith('run_diff_1', 'call_edit_1', false);
    expect(await screen.findByRole('button', { name: 'Reverted' })).toBeDisabled();
  });

  const editHistory = (preview: Record<string, unknown>) => [
    {
      run_id: 'run_diff_2',
      user: 'Rewrite app.py',
      ai: 'Done',
      tool_calls: [
        {
          id: 'call_edit_2',
          name: 'workspace.write_file',
          arguments: { path: 'src/app.py', content: 'x = 3' },
          status: 'succeeded' as const,
          preview: { path: 'src/app.py', diff: '-x = 1\n+x = 3', ...preview },
        },
      ],
    },
  ];

  it('flags truncated diffs and keeps the full arguments available', () => {
    render(<ChatTextArea chatHistory={editHistory({ diff_truncated: true })} />);

    expect(screen.getByRole('note')).toHaveTextContent('Diff truncated');
    expect(screen.getByText('Arguments')).toBeInTheDocument();
  });

  it('offers a confirmed force revert after a conflict', async () => {
    const conflict = new Error('Cannot revert src/app.py: file was modified externally (pass force=true to override)');
    conflict.name = 'RevertConflict';
    const onRevertToolCall = jest.fn()
      .mockRejectedValueOnce(conflict)
      .mockResolvedValueOnce(undefined);
    const confirmSpy = jest.spyOn(window, 'confirm').mockReturnValue(true);
    try {
      render(
        <ChatTextArea
          chatHistory={editHistory({ revertible: true })}
          onRevertToolCall={onRevertToolCall}
        />,
      );

      fireEvent.click(screen.getByRole('button', { name: 'Revert edit' }));
      const alert = await screen.findByRole('alert');
      expect(alert).toHaveTextContent('modified externally');
      expect(alert).not.toHaveTextContent('force=true');

      fireEvent.click(screen.getByRole('button', { name: 'Force revert' }));
      expect(onRevertToolCall).toHaveBeenLastCalledWith('run_diff_2', 'call_edit_2', true);
      expect(await screen.findByRole('button', { name: 'Reverted' })).toBeDisabled();
    } finally {
      confirmSpy.mockRestore();
    }
  });
});
