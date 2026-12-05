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
});
