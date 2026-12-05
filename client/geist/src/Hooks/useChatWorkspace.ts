import { useCallback, useEffect, useRef, useState } from 'react';

const WORKSPACE_FILE_LIMIT = 300;

const chatQuery = (chatId: number | null): string =>
  chatId ? `chat_id=${encodeURIComponent(String(chatId))}` : '';

const readWorkspaceRoot = async (response: Response, fallback: string | null): Promise<string | null> => {
  if (response.status === 204) return fallback;
  try {
    const data = await response.json();
    return typeof data?.workspace_root === 'string' ? data.workspace_root : null;
  } catch {
    return fallback;
  }
};

const readErrorDetail = async (response: Response, fallback: string): Promise<string> => {
  try {
    const body = await response.json();
    if (typeof body?.detail === 'string') return body.detail;
  } catch {
    // Use the fallback message.
  }
  return fallback;
};

/**
 * Tracks the host workspace bound to a chat and its file list for @-autocomplete.
 *
 * Responses that arrive after the chat changes (or after a newer request) are
 * discarded so one chat never shows another chat's workspace or files.
 */
const useChatWorkspace = (chatId: number | null) => {
  const [workspaceRoot, setWorkspaceRoot] = useState<string | null>(null);
  const [workspaceFiles, setWorkspaceFiles] = useState<string[]>([]);
  const generation = useRef(0);
  const fileGeneration = useRef(0);
  const workspaceRootRef = useRef<string | null>(null);

  const loadFiles = useCallback(async (requestGeneration: number, searchQuery = '') => {
    const fileGen = ++fileGeneration.current;
    try {
      const trimmedQuery = searchQuery.trim();
      const query = [
        chatQuery(chatId),
        trimmedQuery ? `query=${encodeURIComponent(trimmedQuery)}` : '',
        `limit=${WORKSPACE_FILE_LIMIT}`,
      ].filter(Boolean).join('&');
      const response = await fetch(`/api/v1/workspace/files?${query}`);
      if (requestGeneration !== generation.current || fileGen !== fileGeneration.current) return;
      if (!response || !response.ok) {
        setWorkspaceFiles([]);
        return;
      }
      const data = await response.json();
      if (requestGeneration !== generation.current || fileGen !== fileGeneration.current) return;
      setWorkspaceFiles(Array.isArray(data?.files) ? data.files : []);
    } catch {
      // Autocomplete degrades gracefully when workspace files are unavailable.
    }
  }, [chatId]);

  useEffect(() => {
    const requestGeneration = ++generation.current;
    fileGeneration.current += 1;
    workspaceRootRef.current = null;
    setWorkspaceRoot(null);
    setWorkspaceFiles([]);
    const load = async () => {
      try {
        const query = chatQuery(chatId);
        const response = await fetch(`/api/v1/workspace${query ? `?${query}` : ''}`);
        if (requestGeneration !== generation.current || !response || !response.ok) return;
        const nextRoot = await readWorkspaceRoot(response, null);
        if (requestGeneration !== generation.current) return;
        workspaceRootRef.current = nextRoot;
        setWorkspaceRoot(nextRoot);
        if (nextRoot) {
          await loadFiles(requestGeneration);
        }
      } catch {
        // Non-fatal in standalone/mocked environments.
      }
    };
    void load();
    return () => {
      generation.current += 1;
      fileGeneration.current += 1;
    };
  }, [chatId, loadFiles]);

  const changeWorkspaceRoot = useCallback(async (nextRoot: string | null) => {
    const query = chatQuery(chatId);
    const response = nextRoot
      ? await fetch('/api/v1/workspace', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            workspace_root: nextRoot,
            ...(chatId ? { chat_id: chatId } : {}),
          }),
        })
      : await fetch(`/api/v1/workspace${query ? `?${query}` : ''}`, { method: 'DELETE' });
    if (!response.ok) {
      throw new Error(await readErrorDetail(response, `Workspace update failed (${response.status})`));
    }
    const requestGeneration = ++generation.current;
    const updatedRoot = await readWorkspaceRoot(response, nextRoot);
    if (requestGeneration !== generation.current) return;
    workspaceRootRef.current = updatedRoot;
    setWorkspaceRoot(updatedRoot);
    if (updatedRoot) {
      await loadFiles(requestGeneration);
    } else {
      fileGeneration.current += 1;
      setWorkspaceFiles([]);
    }
  }, [chatId, loadFiles]);

  const searchWorkspaceFiles = useCallback((searchQuery: string) => {
    if (!workspaceRootRef.current) return;
    void loadFiles(generation.current, searchQuery);
  }, [loadFiles]);

  const refreshWorkspaceFiles = useCallback(() => {
    if (!workspaceRootRef.current) return;
    void loadFiles(generation.current);
  }, [loadFiles]);

  return {
    workspaceRoot,
    workspaceFiles,
    changeWorkspaceRoot,
    searchWorkspaceFiles,
    refreshWorkspaceFiles,
  };
};

export default useChatWorkspace;
