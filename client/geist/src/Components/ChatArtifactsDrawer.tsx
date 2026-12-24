import React, { useEffect, useState } from 'react';
import { ChatArtifactItem, ChatArtifactSearchMatch } from '../chatTypes';

export interface ChatArtifactsDrawerProps {
  open: boolean;
  artifacts: ChatArtifactItem[];
  collaborationError?: string | null;
  onClose: () => void;
  onCreateArtifact: (input: { title: string; content: string; kind?: string }) => Promise<ChatArtifactItem>;
  onUpdateArtifact: (
    artifactId: string,
    input: { title?: string; content?: string; kind?: string; expected_version?: number }
  ) => Promise<ChatArtifactItem>;
  onDeleteArtifact: (artifactId: string) => Promise<void>;
  onSearchArtifacts: (query: string) => Promise<ChatArtifactSearchMatch[]>;
  onReload: () => Promise<void>;
}

export default function ChatArtifactsDrawer({
  open,
  artifacts,
  collaborationError,
  onClose,
  onCreateArtifact,
  onUpdateArtifact,
  onDeleteArtifact,
  onSearchArtifacts,
  onReload,
}: ChatArtifactsDrawerProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [searchMatches, setSearchMatches] = useState<ChatArtifactSearchMatch[] | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState('');
  const [editContent, setEditContent] = useState('');
  const [baseVersion, setBaseVersion] = useState<number | null>(null);
  const [dirty, setDirty] = useState(false);
  const [newTitle, setNewTitle] = useState('');
  const [newKind, setNewKind] = useState('markdown');
  const [newContent, setNewContent] = useState('');
  const [creating, setCreating] = useState(false);
  const [saving, setSaving] = useState(false);
  const [statusError, setStatusError] = useState<string | null>(null);

  const selectedArtifact = artifacts.find((item) => item.artifact_id === selectedId) ?? null;

  useEffect(() => {
    if (!selectedArtifact) {
      setBaseVersion(null);
      setDirty(false);
      return;
    }
    if (!dirty) {
      setEditTitle(selectedArtifact.title);
      setEditContent(selectedArtifact.content);
      setBaseVersion(selectedArtifact.version);
    }
  }, [selectedArtifact, dirty]);

  if (!open) {
    return null;
  }

  const selectArtifact = (artifactId: string) => {
    setSelectedId(artifactId);
    setDirty(false);
    setStatusError(null);
    const target = artifacts.find((item) => item.artifact_id === artifactId);
    if (target) {
      setEditTitle(target.title);
      setEditContent(target.content);
      setBaseVersion(target.version);
    }
  };

  const handleReloadSelected = () => {
    if (!selectedArtifact) return;
    setEditTitle(selectedArtifact.title);
    setEditContent(selectedArtifact.content);
    setBaseVersion(selectedArtifact.version);
    setDirty(false);
    setStatusError(null);
  };

  const handleSearch = async (event: React.FormEvent) => {
    event.preventDefault();
    const trimmed = searchQuery.trim();
    if (!trimmed) {
      setSearchMatches(null);
      setStatusError(null);
      return;
    }
    setStatusError(null);
    try {
      const matches = await onSearchArtifacts(trimmed);
      setSearchMatches(matches);
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : 'Unable to search artifacts');
    }
  };

  const handleCreate = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!newTitle.trim()) {
      setStatusError('Artifact title is required.');
      return;
    }
    setCreating(true);
    setStatusError(null);
    try {
      const created = await onCreateArtifact({
        title: newTitle.trim(),
        content: newContent,
        kind: newKind,
      });
      setNewTitle('');
      setNewContent('');
      setSelectedId(created.artifact_id);
      setEditTitle(created.title);
      setEditContent(created.content);
      setBaseVersion(created.version);
      setDirty(false);
      setSearchMatches(null);
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : 'Unable to create artifact');
    } finally {
      setCreating(false);
    }
  };

  const handleSave = async () => {
    if (!selectedArtifact) return;
    setSaving(true);
    setStatusError(null);
    try {
      const updated = await onUpdateArtifact(selectedArtifact.artifact_id, {
        title: editTitle.trim() || selectedArtifact.title,
        content: editContent,
        expected_version: baseVersion ?? selectedArtifact.version,
      });
      setEditTitle(updated.title);
      setEditContent(updated.content);
      setBaseVersion(updated.version);
      setDirty(false);
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : 'Unable to save artifact');
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (artifactId: string) => {
    setStatusError(null);
    try {
      await onDeleteArtifact(artifactId);
      if (selectedId === artifactId) {
        setSelectedId(null);
        setBaseVersion(null);
        setDirty(false);
      }
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : 'Unable to delete artifact');
    }
  };

  const displayedList: Array<{
    artifact_id: string;
    title: string;
    kind: string;
    version: number;
    snippet?: string;
    updated_by_name?: string | null;
  }> =
    searchMatches !== null
      ? searchMatches
          .map((match) => {
            const live = artifacts.find((item) => item.artifact_id === match.artifact_id);
            if (!live) {
              return null;
            }
            return {
              ...live,
              snippet: match.snippet,
            };
          })
          .filter(
            (item): item is ChatArtifactItem & { snippet: string } => item !== null
          )
      : artifacts;

  const hasRemoteConflict = Boolean(
    dirty &&
      selectedArtifact &&
      baseVersion !== null &&
      selectedArtifact.version !== baseVersion
  );

  const visibleError = statusError || collaborationError;

  return (
    <aside
      aria-label="Chat artifacts"
      style={{
        padding: 12,
        borderBottom: '1px solid var(--geist-color-border)',
        background: 'var(--geist-color-surface-strong)',
        display: 'flex',
        flexDirection: 'column',
        gap: 10,
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <strong>Shared Chat Artifacts</strong>
        <div style={{ display: 'flex', gap: 6 }}>
          <button type="button" className="button" onClick={() => void onReload()}>
            Refresh
          </button>
          <button type="button" className="button" onClick={onClose}>
            Close
          </button>
        </div>
      </div>

      <form onSubmit={handleSearch} style={{ display: 'flex', gap: 6 }}>
        <input
          type="search"
          placeholder="Search chat artifacts..."
          aria-label="Search chat artifacts"
          value={searchQuery}
          onChange={(e) => {
            setSearchQuery(e.target.value);
            if (!e.target.value.trim()) setSearchMatches(null);
          }}
        />
        <button type="submit" className="button">
          Search
        </button>
      </form>

      {visibleError && (
        <div role="alert" className="input-help">
          {visibleError}
        </div>
      )}

      {displayedList.length === 0 ? (
        <p className="input-help" style={{ margin: 0 }}>
          {searchMatches !== null
            ? 'No matching artifacts in this chat.'
            : 'No artifacts yet. Ask the assistant to create one or add one below.'}
        </p>
      ) : (
        <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column', gap: 6 }}>
          {displayedList.map((item) => (
            <li
              key={item.artifact_id}
              style={{
                padding: 8,
                borderRadius: 'var(--geist-radius-md)',
                border: '1px solid var(--geist-color-border)',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: 8,
              }}
            >
              <div>
                <button
                  type="button"
                  className="button"
                  onClick={() => selectArtifact(item.artifact_id)}
                >
                  {item.title}
                </button>{' '}
                <small className="input-help">
                  {item.kind} · v{item.version}
                  {item.updated_by_name ? ` · edited by ${item.updated_by_name}` : ''}
                </small>
                {item.snippet && (
                  <div className="input-help" style={{ marginTop: 4 }}>
                    {item.snippet}
                  </div>
                )}
              </div>
              <button
                type="button"
                className="button"
                onClick={() => void handleDelete(item.artifact_id)}
              >
                Delete
              </button>
            </li>
          ))}
        </ul>
      )}

      {selectedArtifact && (
        <div
          aria-label="Artifact editor"
          style={{
            padding: 10,
            borderRadius: 'var(--geist-radius-md)',
            border: '1px solid var(--geist-color-border)',
            display: 'flex',
            flexDirection: 'column',
            gap: 8,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span>
              Editing <strong>{selectedArtifact.title}</strong> (v{baseVersion ?? selectedArtifact.version})
            </span>
            <button
              type="button"
              className="button"
              disabled={saving}
              onClick={() => void handleSave()}
            >
              {saving ? 'Saving...' : 'Save changes'}
            </button>
          </div>
          {hasRemoteConflict && (
            <div
              role="status"
              className="input-help"
              style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}
            >
              <span>
                Changed to v{selectedArtifact.version}
                {selectedArtifact.updated_by_name
                  ? ` by ${selectedArtifact.updated_by_name}`
                  : ''}{' '}
                while you were editing.
              </span>
              <button
                type="button"
                className="button"
                onClick={handleReloadSelected}
              >
                Reload latest
              </button>
            </div>
          )}
          <input
            type="text"
            aria-label="Edit artifact title"
            value={editTitle}
            onChange={(e) => {
              setEditTitle(e.target.value);
              setDirty(true);
            }}
          />
          <textarea
            aria-label="Edit artifact content"
            rows={6}
            value={editContent}
            onChange={(e) => {
              setEditContent(e.target.value);
              setDirty(true);
            }}
          />
        </div>
      )}

      <details>
        <summary>New artifact</summary>
        <form
          onSubmit={handleCreate}
          style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8 }}
        >
          <div style={{ display: 'flex', gap: 6 }}>
            <input
              type="text"
              placeholder="Title"
              aria-label="New artifact title"
              value={newTitle}
              onChange={(e) => setNewTitle(e.target.value)}
            />
            <select
              aria-label="New artifact kind"
              value={newKind}
              onChange={(e) => setNewKind(e.target.value)}
            >
              <option value="markdown">Markdown</option>
              <option value="code">Code</option>
              <option value="json">JSON</option>
              <option value="text">Text</option>
            </select>
          </div>
          <textarea
            rows={4}
            placeholder="Artifact content..."
            aria-label="New artifact content"
            value={newContent}
            onChange={(e) => setNewContent(e.target.value)}
          />
          <button type="submit" className="button" disabled={creating}>
            {creating ? 'Creating...' : 'Create artifact'}
          </button>
        </form>
      </details>
    </aside>
  );
}
