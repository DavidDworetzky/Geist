import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import ChatCollaborationBar from '../ChatCollaborationBar';

describe('ChatCollaborationBar', () => {
  it('renders multiplayer presence, typing, and active steering indicators', () => {
    render(
      <ChatCollaborationBar
        chatId={42}
        shared
        participants={[
          {
            participant_id: 1,
            chat_session_id: 42,
            pitchblend_sub: 'pb_alice',
            display_name: 'Alice',
            role: 'collaborator',
            added_at: '2026-12-05T12:00:00Z',
          },
        ]}
        presence={[
          {
            sub: 'pb_alice',
            display_name: 'Alice',
            role: 'collaborator',
            connections: 1,
            is_typing: true,
            connected_at: '2026-12-05T12:00:00Z',
          },
        ]}
        typingUsers={[{ sub: 'pb_alice', display_name: 'Alice', role: 'collaborator' }]}
        activeRunId="run_123"
        artifactCount={2}
        artifactsOpen={false}
        onToggleArtifacts={jest.fn()}
        onInviteParticipant={jest.fn()}
        onRevokeParticipant={jest.fn()}
      />
    );

    expect(screen.getByTestId('shared-chat-badge')).toHaveTextContent('Shared session (1)');
    expect(screen.getByText(/Alice is typing/i)).toBeInTheDocument();
    expect(screen.getByText(/Live turn active/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Artifacts (2)' })).toBeInTheDocument();
  });

  it('invites a Pitchblend login, displays the GeistShare token, and clears it on chat change', async () => {
    const onInvite = jest.fn().mockResolvedValue({
      participant: {
        participant_id: 2,
        chat_session_id: 42,
        pitchblend_sub: 'pb_bob',
        display_name: 'Bob',
        role: 'collaborator',
        added_at: '2026-12-05T12:05:00Z',
      },
      share_token: 'v1.sample.token',
      auth_scheme: 'GeistShare',
    });

    const { rerender } = render(
      <ChatCollaborationBar
        chatId={42}
        shared={false}
        participants={[]}
        presence={[]}
        typingUsers={[]}
        activeRunId={null}
        artifactCount={0}
        artifactsOpen={false}
        error="Failed to load participants (500)"
        onToggleArtifacts={jest.fn()}
        onInviteParticipant={onInvite}
        onRevokeParticipant={jest.fn()}
      />
    );

    expect(screen.getByRole('alert')).toHaveTextContent('Failed to load participants (500)');

    fireEvent.click(screen.getByRole('button', { name: 'Share' }));
    fireEvent.change(screen.getByLabelText('Pitchblend login ID'), {
      target: { value: 'pb_bob' },
    });
    fireEvent.change(screen.getByLabelText('Display name'), {
      target: { value: 'Bob' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Add collaborator' }));

    await waitFor(() => {
      expect(onInvite).toHaveBeenCalledWith('pb_bob', 'Bob');
    });
    expect(await screen.findByText('v1.sample.token')).toBeInTheDocument();

    // Switching chats must close the share panel and clear the previous chat's token.
    rerender(
      <ChatCollaborationBar
        chatId={99}
        shared={false}
        participants={[]}
        presence={[]}
        typingUsers={[]}
        activeRunId={null}
        artifactCount={0}
        artifactsOpen={false}
        onToggleArtifacts={jest.fn()}
        onInviteParticipant={onInvite}
        onRevokeParticipant={jest.fn()}
      />
    );

    expect(screen.queryByText('v1.sample.token')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Pitchblend login ID')).not.toBeInTheDocument();
  });
});
