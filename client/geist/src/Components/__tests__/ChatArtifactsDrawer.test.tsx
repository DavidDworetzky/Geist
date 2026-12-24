import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import ChatArtifactsDrawer from '../ChatArtifactsDrawer';
import { ChatArtifactItem } from '../../chatTypes';

const SAMPLE_ARTIFACT: ChatArtifactItem = {
  artifact_id: 'art_1',
  chat_session_id: 42,
  title: 'Architecture Spec',
  kind: 'markdown',
  mime_type: 'text/markdown',
  content: '# Spec\nInitial version',
  version: 1,
  created_by_name: 'Host',
  updated_by_name: 'Alice',
  created_at: '2026-12-05T12:00:00Z',
  updated_at: '2026-12-05T12:01:00Z',
};

describe('ChatArtifactsDrawer', () => {
  it('searches, opens, and updates a shared chat artifact with optimistic concurrency', async () => {
    const onSearch = jest.fn().mockResolvedValue([
      {
        ...SAMPLE_ARTIFACT,
        snippet: '# Spec Initial version',
        score: 4.0,
      },
    ]);
    const onUpdate = jest.fn().mockResolvedValue({
      ...SAMPLE_ARTIFACT,
      content: '# Spec\nEdited by Bob',
      version: 2,
    });

    render(
      <ChatArtifactsDrawer
        open
        artifacts={[SAMPLE_ARTIFACT]}
        onClose={jest.fn()}
        onCreateArtifact={jest.fn()}
        onUpdateArtifact={onUpdate}
        onDeleteArtifact={jest.fn()}
        onSearchArtifacts={onSearch}
        onReload={jest.fn()}
      />
    );

    fireEvent.change(screen.getByLabelText('Search chat artifacts'), {
      target: { value: 'Spec' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Search' }));

    await waitFor(() => {
      expect(onSearch).toHaveBeenCalledWith('Spec');
    });

    fireEvent.click(screen.getByRole('button', { name: 'Architecture Spec' }));
    fireEvent.change(screen.getByLabelText('Edit artifact content'), {
      target: { value: '# Spec\nEdited by Bob' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }));

    await waitFor(() => {
      expect(onUpdate).toHaveBeenCalledWith('art_1', {
        title: 'Architecture Spec',
        content: '# Spec\nEdited by Bob',
        expected_version: 1,
      });
    });
  });

  it('preserves unsaved edits across remote updates, sends base version, and allows explicit reload', async () => {
    const onUpdate = jest.fn().mockRejectedValue(new Error('Version conflict'));

    const { rerender } = render(
      <ChatArtifactsDrawer
        open
        artifacts={[SAMPLE_ARTIFACT]}
        onClose={jest.fn()}
        onCreateArtifact={jest.fn()}
        onUpdateArtifact={onUpdate}
        onDeleteArtifact={jest.fn()}
        onSearchArtifacts={jest.fn()}
        onReload={jest.fn()}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: 'Architecture Spec' }));
    fireEvent.change(screen.getByLabelText('Edit artifact content'), {
      target: { value: '# Spec\nMy unsaved draft' },
    });

    // Simulate a remote artifact_updated event advancing to v2.
    const remoteUpdated: ChatArtifactItem = {
      ...SAMPLE_ARTIFACT,
      content: '# Spec\nRemote edit from Carol',
      version: 2,
      updated_by_name: 'Carol',
    };
    rerender(
      <ChatArtifactsDrawer
        open
        artifacts={[remoteUpdated]}
        onClose={jest.fn()}
        onCreateArtifact={jest.fn()}
        onUpdateArtifact={onUpdate}
        onDeleteArtifact={jest.fn()}
        onSearchArtifacts={jest.fn()}
        onReload={jest.fn()}
      />
    );

    expect(screen.getByLabelText('Edit artifact content')).toHaveValue('# Spec\nMy unsaved draft');
    expect(screen.getByText(/Changed to v2 by Carol while you were editing/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }));
    await waitFor(() => {
      expect(onUpdate).toHaveBeenCalledWith('art_1', {
        title: 'Architecture Spec',
        content: '# Spec\nMy unsaved draft',
        expected_version: 1,
      });
    });
    expect(await screen.findByRole('alert')).toHaveTextContent('Version conflict');

    fireEvent.click(screen.getByRole('button', { name: 'Reload latest' }));
    expect(screen.getByLabelText('Edit artifact content')).toHaveValue(
      '# Spec\nRemote edit from Carol'
    );
  });

  it('keeps search rows in sync with live artifacts and surfaces search errors', async () => {
    const onSearch = jest
      .fn()
      .mockResolvedValueOnce([
        {
          ...SAMPLE_ARTIFACT,
          snippet: 'Initial snippet',
          score: 3.0,
        },
      ])
      .mockRejectedValueOnce(new Error('Search service unavailable'));

    const { rerender } = render(
      <ChatArtifactsDrawer
        open
        artifacts={[SAMPLE_ARTIFACT]}
        onClose={jest.fn()}
        onCreateArtifact={jest.fn()}
        onUpdateArtifact={jest.fn()}
        onDeleteArtifact={jest.fn()}
        onSearchArtifacts={onSearch}
        onReload={jest.fn()}
      />
    );

    fireEvent.change(screen.getByLabelText('Search chat artifacts'), {
      target: { value: 'Spec' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Search' }));

    expect(await screen.findByText('Initial snippet')).toBeInTheDocument();

    // Remote title/version change updates the displayed search row.
    rerender(
      <ChatArtifactsDrawer
        open
        artifacts={[{ ...SAMPLE_ARTIFACT, title: 'Renamed Spec', version: 2 }]}
        onClose={jest.fn()}
        onCreateArtifact={jest.fn()}
        onUpdateArtifact={jest.fn()}
        onDeleteArtifact={jest.fn()}
        onSearchArtifacts={onSearch}
        onReload={jest.fn()}
      />
    );
    expect(screen.getByRole('button', { name: 'Renamed Spec' })).toBeInTheDocument();
    expect(screen.getByText(/v2/)).toBeInTheDocument();

    // Deleting the artifact removes it from search results.
    rerender(
      <ChatArtifactsDrawer
        open
        artifacts={[]}
        onClose={jest.fn()}
        onCreateArtifact={jest.fn()}
        onUpdateArtifact={jest.fn()}
        onDeleteArtifact={jest.fn()}
        onSearchArtifacts={onSearch}
        onReload={jest.fn()}
      />
    );
    expect(screen.getByText(/No matching artifacts in this chat/i)).toBeInTheDocument();

    // Search errors are caught and displayed in an alert.
    fireEvent.click(screen.getByRole('button', { name: 'Search' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Search service unavailable');
  });
});
