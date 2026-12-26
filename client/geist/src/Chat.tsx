import React, { useState, useEffect, useRef, useLayoutEffect, useCallback, useMemo } from 'react';
import { profileStorageKey } from './agentProfiles';
import useCompleteText from './Hooks/useCompleteText';
import useChatImages from './Hooks/useChatImages';
import { ScreenshotDraft, ScreenshotPicker } from './Components/ChatImages';
import useGetChatSessions from './Hooks/useGetChatSessions';
import useFileContext from './Hooks/useFileContext';
import useUserSettings, { PrivacyMode } from './Hooks/useUserSettings';
import useLocalRuntimeReadiness from './Hooks/useLocalRuntimeReadiness';
import useLocalArtifacts, { isArtifactInstalling } from './Hooks/useLocalArtifacts';
import useChatMemory, { MemoryScope } from './Hooks/useChatMemory';
import useOverflowObserver from './Hooks/useOverflowObserver';
import useChatWorkspace from './Hooks/useChatWorkspace';
import ChatTextArea from './Components/ChatTextArea';
import { useSideConversation, sideCommand } from './Components/SideConversation';
import ChatMessageSearch, { MessageMatch } from './Components/ChatMessageSearch';
import { MediaComposer } from './Media';
import EnhancedChatInput from './Components/EnhancedChatInput';
import ChatMemoryControls from './Components/ChatMemoryControls';
import ChatPrivacyControls from './Components/ChatPrivacyControls';
import MemoryExplorer from './Components/MemoryExplorer';
import SkillLibrary from './Components/SkillLibrary';
import SessionTools from './Components/SessionTools';
import { pin, SelectedSkill } from './Components/skillApi';
import TurnOptions from './Components/TurnOptions';
import StagePanelIcon from './Components/StagePanelIcon';
import ModelLoadFailureModal from './Components/ModelLoadFailureModal';
import { ChatImageRequest, ChatPair, ChatHistory, ChatTurnResult, ToolApprovalDecision, TurnOptions as Options } from './chatTypes';
import { NavLink, useNavigate, useParams } from 'react-router-dom';

const PAGE_SIZE = 20;
const CHAT_DRAWER_STORAGE_KEY = 'geist.chatDrawerState';
const CHAT_TITLES_STORAGE_KEY = 'geist.chatTitles';

type ChatDrawerState = 'minimized' | 'expanded';
type ChatTitles = Record<string, string>;

interface ChatSessionListItem {
  id: number;
  name: string;
  link: string;
  date: Date;
  folderId: number | null;
  memoryEnabled: boolean;
  memoryMode: 'public' | 'private';
}

export const turnBelongsToChatSelection = (
  turn: Pick<ChatTurnResult, 'origin_chat_id' | 'chat_id'>,
  routeChatId: number | null,
  stateChatId: number | null,
): boolean => {
  if (routeChatId !== null) {
    return turn.origin_chat_id === routeChatId || turn.chat_id === routeChatId;
  }
  if (stateChatId !== null) {
    return turn.origin_chat_id === stateChatId || turn.chat_id === stateChatId;
  }
  return turn.origin_chat_id === null;
};

function getInitialDrawerState(): ChatDrawerState {
  if (typeof window === 'undefined') {
    return 'minimized';
  }

  return window.localStorage.getItem(profileStorageKey(CHAT_DRAWER_STORAGE_KEY)) === 'expanded' ? 'expanded' : 'minimized';
}
function getInitialChatTitles(): ChatTitles {
  if (typeof window === 'undefined') {
    return {};
  }

  try {
    const savedTitles = JSON.parse(window.localStorage.getItem(profileStorageKey(CHAT_TITLES_STORAGE_KEY)) || '{}');
    return savedTitles && typeof savedTitles === 'object' ? savedTitles : {};
  } catch {
    return {};
  }
}

const Chat = () => {
  const { chatId } = useParams<{ chatId?: string }>();
  const navigate = useNavigate();
  const [chatHistory, setChatHistory] = useState<ChatHistory>();
  const [chatDrawerState, setChatDrawerState] = useState<ChatDrawerState>(getInitialDrawerState);
  const [chatSearch, setChatSearch] = useState('');
  const [searchTarget, setSearchTarget] = useState<MessageMatch | null>(null);
  const [missingSearchMessage, setMissingSearchMessage] = useState(false);
  const firstLoadedTurn = useRef(0);
  const loadedHistoryChat = useRef<string>();
  const [historyPrivacy, setHistoryPrivacy] = useState<{ chatId: string; localOnly: boolean }>();
  const [chatTitles, setChatTitles] = useState<ChatTitles>(getInitialChatTitles);
  const [editingChatId, setEditingChatId] = useState<number | null>(null);
  const [chatTitleDraft, setChatTitleDraft] = useState('');
  const [chatTitleError, setChatTitleError] = useState('');
  const [folderFilter, setFolderFilter] = useState<number | 'all'>('all');
  const [isCreatingFolder, setIsCreatingFolder] = useState(false);
  const [folderNameDraft, setFolderNameDraft] = useState('');
  const [folderCreateError, setFolderCreateError] = useState('');
  const [editingFolderId, setEditingFolderId] = useState<number | null>(null);
  const [folderRenameDraft, setFolderRenameDraft] = useState('');
  const [confirmDeleteFolderId, setConfirmDeleteFolderId] = useState<number | null>(null);
  const [openChatMenuId, setOpenChatMenuId] = useState<number | null>(null);
  const [movingChatId, setMovingChatId] = useState<number | null>(null);
  const [deletingChatId, setDeletingChatId] = useState<number | null>(null);
  const [deleteError, setDeleteError] = useState('');
  const chatMenuHostRef = useRef<HTMLDivElement>(null);
  const chatMenuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const { chatSessions, loading: isChatSessionLoading, error: chatSessionError, loadMore: loadMoreSessions, hasMore: hasMoreSessions, refreshChatSessions } = useGetChatSessions();
  const [userInput, setUserInput] = useState('');
  const draftBranch = useRef<{ id: number; text: string } | null>(null);
  const [fileContextInfo, setFileContextInfo] = useState<string>('');
  const [localInstallRetryError, setLocalInstallRetryError] = useState<string | null>(null);
  const {
    settings: userSettings,
    loading: userSettingsLoading,
    updateSettings: updateUserSettings,
  } = useUserSettings();
  const [isPrivacyUpdating, setIsPrivacyUpdating] = useState(false);
  const [privacyError, setPrivacyError] = useState<string | null>(null);
  const activePrivacyMode: PrivacyMode = userSettings?.privacy_mode ?? 'standard';

  const handlePrivacyModeChange = async (mode: PrivacyMode) => {
    setIsPrivacyUpdating(true);
    setPrivacyError(null);
    try {
      await updateUserSettings({ privacy_mode: mode });
    } catch (err) {
      setPrivacyError(err instanceof Error ? err.message : 'Failed to update privacy mode');
    } finally {
      setIsPrivacyUpdating(false);
    }
  };

  const handleEnableIncognito = async () => {
    setIsPrivacyUpdating(true);
    setPrivacyError(null);
    try {
      if (activePrivacyMode !== 'local_only') {
        await updateUserSettings({ privacy_mode: 'local_only' });
      }
      if (memorySettings.memory_enabled) {
        await changeMemoryScope({ kind: 'disabled' });
      }
    } catch (err) {
      setPrivacyError(err instanceof Error ? err.message : 'Failed to enable incognito mode');
    } finally {
      setIsPrivacyUpdating(false);
    }
  };
  const {
    artifacts: localArtifacts,
    loaded: localArtifactsLoaded,
    error: localArtifactsError,
    refreshLocalArtifacts,
    downloadArtifact,
  } = useLocalArtifacts({
    enabled: userSettings?.default_agent_type === 'local',
    pollWhileBusy: true,
  });
  const configuredLocalArtifact = userSettings ? localArtifacts.find(artifact => (
    artifact.id === userSettings.default_local_artifact_id
    || (!userSettings.default_local_artifact_id
      && artifact.model_id === userSettings.default_local_model)
  )) : undefined;
  const localArtifactInstalled = configuredLocalArtifact?.status === 'installed'
    && configuredLocalArtifact.supported !== false;
  const localArtifactInstalling = isArtifactInstalling(configuredLocalArtifact);
  const localArtifactCancelling = configuredLocalArtifact?.status === 'cancelling';
  const localArtifactFailed = configuredLocalArtifact?.status === 'failed';
  const localArtifactUnsupported = configuredLocalArtifact?.supported === false;
  const {
    status: localRuntimeStatus,
    retry: retryLocalRuntime,
  } = useLocalRuntimeReadiness(userSettings, localArtifactInstalled);
  const {
    completeText,
    steerRun,
    steeringError,
    steeringStatus,
    isSteering,
    cancelGeneration,
    resetChatSession,
    loading: isLoading,
    error,
    completedTurn,
    activeTurn,
    state_chat_id,
  } = useCompleteText(userSettings);
  const [retriedGenerationFailure, setRetriedGenerationFailure] = useState<string | null>(null);
  const generationMemoryFailure = activeTurn?.status === 'failed'
    && activeTurn.model_load?.error_code
    && activeTurn.model_load.model_id === userSettings?.default_local_model
    && turnBelongsToChatSelection(activeTurn, chatId ? parseInt(chatId, 10) : null, state_chat_id)
    ? activeTurn.model_load : null;
  const generationFailureKey = generationMemoryFailure ? JSON.stringify(generationMemoryFailure) : null;
  const newerRuntimeAttempt = generationMemoryFailure && localRuntimeStatus?.updated_at
    && Date.parse(localRuntimeStatus.updated_at) > Date.parse(generationMemoryFailure.updated_at);
  const modelFailureStatus = generationFailureKey !== retriedGenerationFailure
    && generationMemoryFailure && !newerRuntimeAttempt
    ? generationMemoryFailure : localRuntimeStatus;
  const localRuntimeBlocking = userSettings?.default_agent_type === 'local'
    && (!localArtifactInstalled || modelFailureStatus?.state !== 'ready');
  const localRuntimeLoading = localArtifactInstalled
    && localRuntimeStatus?.state !== 'ready'
    && localRuntimeStatus?.state !== 'failed';
  let localModelPlaceholder = 'Type your message...';
  if (userSettings?.default_agent_type === 'local') {
    if (!localArtifactsLoaded && !localArtifactsError) localModelPlaceholder = 'Checking model…';
    else if (localArtifactsError || localArtifactUnsupported) localModelPlaceholder = 'Model unavailable';
    else if (localArtifactCancelling) localModelPlaceholder = 'Cancelling…';
    else if (localArtifactInstalling) localModelPlaceholder = 'Installing model…';
    else if (localArtifactFailed) localModelPlaceholder = 'Install failed';
    else if (!localArtifactInstalled) localModelPlaceholder = 'Model not installed';
    else if (modelFailureStatus?.state === 'failed') localModelPlaceholder = 'Model unavailable';
    else if (localRuntimeLoading) localModelPlaceholder = 'Loading model…';
  }
  const runtimeFailed = userSettings?.default_agent_type === 'local'
    && localArtifactInstalled && modelFailureStatus?.state === 'failed';
  const failureKey = runtimeFailed && modelFailureStatus
    ? JSON.stringify([modelFailureStatus.model_id, modelFailureStatus.updated_at, modelFailureStatus.detail])
    : null;
  const [dismissedFailure, setDismissedFailure] = useState<string | null>(null);
  const closeModelFailure = () => setDismissedFailure(failureKey);
  const retryModelFailure = () => {
    closeModelFailure();
    setRetriedGenerationFailure(generationFailureKey);
    retryLocalRuntime();
  };
  const retryLocalInstall = async () => {
    if (!configuredLocalArtifact) return;
    setLocalInstallRetryError(null);
    try {
      await downloadArtifact(configuredLocalArtifact);
    } catch (installError) {
      setLocalInstallRetryError(
        installError instanceof Error ? installError.message : 'Could not install model.',
      );
    }
  };
  const { processMessage, isProcessing: isProcessingFiles, error: fileError } = useFileContext();
  const routeChatId = chatId ? parseInt(chatId, 10) : null;
  const selectedChatId = routeChatId ?? state_chat_id;
  const [libraryOpen, setLibraryOpen] = useState(false);
  const [sessionBlock, setSessionBlock] = useState<'running' | 'review' | null>(null);
  const [pending, setPending] = useState<{ target: number | null; skills: SelectedSkill[] } | null>(null);
  const [runOptions, setRunOptions] = useState<Options>();
  const selectedSkills = pending?.target === selectedChatId ? pending.skills : [];
  useLayoutEffect(() => {
    setPending(previous => previous?.target === selectedChatId ? previous : null);
    setRunOptions(undefined);
    setLibraryOpen(false);
  }, [selectedChatId]);
  const [creationMode, setCreationMode] = useState<'text' | 'image' | 'video'>('text');
  const {
    settings: memorySettings,
    folders,
    loading: isMemoryLoading,
    error: memoryError,
    refreshFolders,
    createFolder,
    renameFolder,
    deleteFolder,
    setScope,
    prepareNewChat,
    setChatFolder,
  } = useChatMemory(selectedChatId);
  const screenshots = useChatImages(routeChatId, state_chat_id,
    activePrivacyMode === 'local_only' && !memorySettings.memory_enabled, userSettings);
  const selectedChat = useRef(selectedChatId);
  useLayoutEffect(() => {
    selectedChat.current = selectedChatId;
    return () => { selectedChat.current = null; };
  }, [selectedChatId]);

  useEffect(() => {
    if (openChatMenuId === null) return undefined;

    const firstItem = chatMenuHostRef.current?.querySelector<HTMLButtonElement>(
      '[role="menu"] button:not(:disabled)',
    );
    firstItem?.focus();

    const handleOutsideClick = (event: MouseEvent) => {
      if (!chatMenuHostRef.current?.contains(event.target as Node)) {
        setOpenChatMenuId(null);
      }
    };
    const handleEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setOpenChatMenuId(null);
        chatMenuTriggerRef.current?.focus();
      }
    };
    document.addEventListener('mousedown', handleOutsideClick);
    document.addEventListener('keydown', handleEscape);
    return () => {
      document.removeEventListener('mousedown', handleOutsideClick);
      document.removeEventListener('keydown', handleEscape);
    };
  }, [openChatMenuId]);

  useEffect(() => {
    if (!chatId && state_chat_id !== null) {
      navigate(`/chat/${state_chat_id}`, { replace: true });
    }
  }, [chatId, navigate, state_chat_id]);

  const [page, setPage] = useState(1);
  const [hasMore, setHasMore] = useState(true);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);
  const {
    ref: chatContainerRef,
    hasOverflow: hasChatScrollbar,
  } = useOverflowObserver<HTMLDivElement>();
  const {
    ref: chatDrawerScrollRef,
    hasOverflow: hasChatDrawerScrollbar,
  } = useOverflowObserver<HTMLDivElement>(chatDrawerState === 'expanded');
  const historyScrollSnapshot = useRef<{ index: number; offset: number } | null>(null);
  const historyGeneration = useRef(0);
  const historyRequestPending = useRef(false);
  const [historyLoadFailed, setHistoryLoadFailed] = useState(false);
  const followLatestRef = useRef(true);
  const [showJumpToLatest, setShowJumpToLatest] = useState(false);

  const jumpToLatest = () => {
    followLatestRef.current = true;
    setShowJumpToLatest(false);
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop = chatContainerRef.current.scrollHeight;
    }
  };

  useLayoutEffect(() => {
    historyGeneration.current += 1;
    firstLoadedTurn.current = 0;
    if (draftBranch.current !== null) {
      const draft = draftBranch.current;
      const selected = String(draft.id) === chatId;
      setUserInput(selected ? draft.text : '');
      if (!selected) draftBranch.current = null;
    }
    loadedHistoryChat.current = undefined;
    setHistoryPrivacy(undefined);
    setMissingSearchMessage(false);
    setSearchTarget(prev => (prev && String(prev.chat_id) === chatId ? prev : null));
    historyRequestPending.current = false;
    setIsLoadingHistory(false);
    setHistoryLoadFailed(false);
    setChatHistory(undefined);
    followLatestRef.current = true;
    historyScrollSnapshot.current = null;
    setShowJumpToLatest(false);
    return () => { historyGeneration.current += 1; };
  }, [chatId]);

  const fetchHistory = useCallback(async (pageNum: number, currentChatId: string) => {
    if (!currentChatId || historyRequestPending.current) return;
    const generation = historyGeneration.current;
    historyRequestPending.current = true;
    setIsLoadingHistory(true);

    try {
      const res = await fetch(`/agent/chat_history/${currentChatId}/paginated?page=${pageNum}&page_size=${PAGE_SIZE}`);
      if (!res.ok) throw new Error('Failed to fetch history');

      const data = await res.json();
      if (generation !== historyGeneration.current) return;
      const newMessages = data.chat_history.map((h: any) => ({
        turn_id: h.turn_id,
        run_id: h.run_id,
        image_ids: h.image_ids,
        user: h.user,
        ai: h.ai,
        status: h.status,
        tool_calls: h.tool_calls,
        artifacts: h.artifacts,
        orchestration: h.orchestration,
        instructions: h.instructions,
      }));

      if (pageNum > 1 && !followLatestRef.current && chatContainerRef.current) {
        const container = chatContainerRef.current;
        const turns = Array.from(container.querySelectorAll<HTMLElement>('.chat-turn'));
        const viewportTop = container.getBoundingClientRect().top;
        const index = turns.findIndex(turn => turn.getBoundingClientRect().bottom > viewportTop);
        if (index >= 0) {
          historyScrollSnapshot.current = {
            index: index + newMessages.length,
            offset: turns[index].getBoundingClientRect().top - viewportTop,
          };
        }
      }
      setChatHistory(prev => {
        if (pageNum === 1) {
          return { chatHistory: newMessages };
        }
        return {
          chatHistory: [...newMessages, ...(prev?.chatHistory || [])]
        };
      });

      const total = data.total_messages || 0;
      setHistoryPrivacy(previous => ({
        chatId: currentChatId,
        localOnly: data.local_only_taint === true
          || (previous?.chatId === currentChatId && previous.localOnly),
      }));
      loadedHistoryChat.current = currentChatId;
      firstLoadedTurn.current = Math.max(0, total - pageNum * PAGE_SIZE);
      setPage(pageNum);
      setHistoryLoadFailed(false);
      setHasMore(!(newMessages.length < PAGE_SIZE || (pageNum * PAGE_SIZE >= total)));
    } catch (err) {
      if (generation !== historyGeneration.current) return;
      setHistoryLoadFailed(true);
      console.error('Error fetching chat history:', err);
    } finally {
      if (generation === historyGeneration.current) {
        historyRequestPending.current = false;
        setIsLoadingHistory(false);
      }
    }
  }, [chatContainerRef]);

  useEffect(() => {
    if (chatId) {
      setPage(1);
      setHasMore(true);
      fetchHistory(1, chatId);
    } else {
      setChatHistory(undefined);
    }
  }, [chatId, fetchHistory]);

  useEffect(() => {
    const container = chatContainerRef.current;
    if (container && chatId && hasMore && !isLoadingHistory && !historyLoadFailed && (chatHistory?.chatHistory?.length ?? 0) > 0) {
      if (container.scrollHeight <= container.clientHeight) {
        const nextPage = page + 1;
        if (chatId) {
          fetchHistory(nextPage, chatId);
        }
      }
    }
  }, [chatContainerRef, chatHistory, hasMore, isLoadingHistory, historyLoadFailed, page, chatId, fetchHistory]);

  const observer = useRef<IntersectionObserver>();
  const lastItemRef = useCallback(
    (node: any) => {
      if (isChatSessionLoading || chatSessionError || typeof IntersectionObserver === 'undefined') return;
      if (observer.current) observer.current.disconnect();
      observer.current = new IntersectionObserver((entries) => {
        if (entries[0].isIntersecting && hasMoreSessions) {
          loadMoreSessions();
        }
      });
      if (node) observer.current.observe(node);
    },
    [isChatSessionLoading, hasMoreSessions, loadMoreSessions, chatSessionError]
  );

  const loadedHistoryLength = chatHistory?.chatHistory?.length ?? 0;
  const handleScroll = useCallback(() => {
    const container = chatContainerRef.current;
    if (container) {
      const nearBottom = container.scrollHeight - container.clientHeight - container.scrollTop <= 48;
      followLatestRef.current = nearBottom;
      setShowJumpToLatest(!nearBottom);
    }
    if (chatContainerRef.current && chatId && loadedHistoryLength > 0) {
      const { scrollTop } = chatContainerRef.current;
      if (scrollTop <= 10 && hasMore && !isLoadingHistory) {
        const nextPage = page + 1;
        if (chatId) {
          fetchHistory(nextPage, chatId);
        }
      }
    }
  }, [chatContainerRef, hasMore, isLoadingHistory, page, chatId, loadedHistoryLength, fetchHistory]);

  useEffect(() => {
    const container = chatContainerRef.current;
    if (container) {
      container.addEventListener('scroll', handleScroll);
      return () => container.removeEventListener('scroll', handleScroll);
    }
  }, [chatContainerRef, handleScroll]);

  const chatWithServer = async (input: string, attachments?: ChatImageRequest, signal?: AbortSignal) => {
    const parsedChatId = routeChatId ?? state_chat_id;
    const generation = historyGeneration.current;
    try {
      const processedMessage = await processMessage(input);
      if (signal?.aborted || parsedChatId !== selectedChat.current || generation !== historyGeneration.current) return false;

      if (processedMessage.contexts.length > 0) {
        const contextInfo = `Files referenced: ${processedMessage.contexts.map(c => c.filename).join(', ')}`;
        setFileContextInfo(contextInfo);
      } else {
        setFileContextInfo('');
      }

      const messageToSend = processedMessage.enhancedMessage || input;
      const memory = {
        memory_enabled: memorySettings.memory_enabled,
        memory_mode: memorySettings.memory_mode,
        folder_id: memorySettings.folder_id,
      };
      const options = {
        ...(selectedSkills.length && { skills: selectedSkills.map(pin) }),
        ...(runOptions && { runOptions }),
        ...((selectedSkills.length || runOptions) && {
          onRejected: () => {
            if (signal?.aborted || parsedChatId !== selectedChat.current || generation !== historyGeneration.current) return;
            if (!attachments) setUserInput(current => current || input);
            if (selectedSkills.length) {
              setPending(current => current ?? { target: parsedChatId, skills: selectedSkills });
            }
            if (runOptions) setRunOptions(current => current ?? runOptions);
          },
        }),
      };
      setPending(null);
      setRunOptions(undefined);
      if (attachments) {
        let completed = false;
        await completeText(messageToSend, parsedChatId, memory, {
          ...options, attachments, signal, onFinal: () => { completed = true; },
        });
        if (completed && !signal?.aborted) setUserInput('');
        return completed;
      }
      if (selectedSkills.length || runOptions) {
        await completeText(messageToSend, parsedChatId, memory, options);
      } else {
        await completeText(messageToSend, parsedChatId, memory);
      }
      return true;
    } catch (err) {
      if (!attachments) console.error('Error chatting with server:', err);
      return false;
    }
  };

  const chatSessionLinks = useMemo<ChatSessionListItem[]>(() => {
    if (!chatSessions) {
      return [];
    }

    return chatSessions
      .map((session) => {
        const date = new Date(session.create_date);
        const firstLine = session.chat_history[0]?.user?.split('\n')[0]?.trim() || 'New Chat';
        const defaultName = firstLine.split(/\s+/).slice(0, 6).join(' ');
        return {
          id: session.chat_id,
          name: chatTitles[String(session.chat_id)] || defaultName,
          link: `/chat/${session.chat_id}`,
          date,
          folderId: session.folder_id,
          memoryEnabled: session.memory_enabled,
          memoryMode: session.memory_mode,
        };
      })
      .sort((a, b) => b.date.getTime() - a.date.getTime());
  }, [chatSessions, chatTitles]);
  useEffect(() => {
    if (!completedTurn) return;
    const belongsToCurrentChat = turnBelongsToChatSelection(
      completedTurn,
      routeChatId,
      state_chat_id,
    );
    if (!belongsToCurrentChat) return;

    const newHistory: ChatPair = {
      run_id: completedTurn.run_id,
      image_ids: completedTurn.image_ids,
      user: completedTurn.prompt,
      ai: completedTurn.message,
      tool_calls: completedTurn.tool_calls,
      artifacts: completedTurn.artifacts,
      orchestration: completedTurn.orchestration,
      instructions: completedTurn.instructions,
    };
    setChatHistory(previous => {
      const existingHistory = previous?.chatHistory ?? [];
      if (
        completedTurn.run_id &&
        existingHistory.some((turn) => turn.run_id === completedTurn.run_id)
      ) {
        return previous;
      }
      return { chatHistory: [...existingHistory, newHistory] };
    });
    void Promise.all([
      refreshChatSessions(),
      refreshFolders(),
    ]);
  }, [completedTurn, refreshChatSessions, refreshFolders, routeChatId, state_chat_id]);

  const waitingForHistory = Boolean(chatId && historyPrivacy?.chatId !== chatId);
  const sideDisabled = Boolean(userSettingsLoading || localRuntimeBlocking || waitingForHistory);
  const side = useSideConversation({
    chatId, assignedId: state_chat_id, disabled: sideDisabled, userSettings,
    localOnly: historyPrivacy?.localOnly || activePrivacyMode === 'local_only'
      || userSettings?.default_agent_type !== 'online',
  });
  const command = sideCommand(userInput);
  const deletingCurrentChat = deletingChatId !== null && deletingChatId === selectedChatId;
  const submitDisabled = screenshots.busy || deletingCurrentChat || (command
    ? localRuntimeBlocking
    : (!isLoading && !!sessionBlock) || isSteering || (isLoading && (!activeTurn?.run_id || activeTurn.status === 'cancelling'))
      || isProcessingFiles || isMemoryLoading || localRuntimeBlocking);
  const imagesBlocked = screenshots.attachments.length > 0
    && Boolean(command || isLoading || userSettingsLoading || isPrivacyUpdating);

  const handleSubmit = async (message: string) => {
    if (message.trim() && !submitDisabled && !imagesBlocked) {
      const requestedSide = sideCommand(message);
      if (requestedSide) {
        if (sideDisabled || requestedSide.question.length > 20000) return;
        side.open(displayedHistory, requestedSide.question);
        if (!side.busy || !requestedSide.question) setUserInput('');
        return;
      }
      jumpToLatest();
      if (isLoading) {
        if (await steerRun(message)) {
          setUserInput(current => current === message ? '' : current);
        }
        return;
      }
      if (screenshots.attachments.length) {
        await screenshots.submit((request, signal) => chatWithServer(message, request, signal));
      } else {
        setUserInput('');
        await chatWithServer(message);
      }
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (userInput.trim() && !submitDisabled) {
        void handleSubmit(userInput);
      }
    }
  };

  const setDrawerState = useCallback((nextState: ChatDrawerState) => {
    setChatDrawerState(nextState);
    window.localStorage.setItem(profileStorageKey(CHAT_DRAWER_STORAGE_KEY), nextState);
    if (nextState === 'minimized') {
      setEditingChatId(null);
      setChatTitleDraft('');
      setChatTitleError('');
      setOpenChatMenuId(null);
    }
  }, []);

  const openSource = useCallback((target: MessageMatch) => {
    setMissingSearchMessage(false);
    setSearchTarget(target);
    setDrawerState('minimized');
    if (String(target.chat_id) !== chatId) {
      navigate(`/chat/${target.chat_id}`);
    } else if (target.turn_id !== undefined) {
      // Supersede any older page in flight. Live completions only get their
      // persisted turn IDs on a fresh history read.
      historyGeneration.current += 1;
      historyRequestPending.current = false;
      loadedHistoryChat.current = undefined;
      setHistoryLoadFailed(false);
      void fetchHistory(1, chatId);
    }
  }, [chatId, fetchHistory, navigate, setDrawerState]);

  const beginChat = (scope: MemoryScope) => {
    screenshots.clear();
    side.close();
    jumpToLatest();
    prepareNewChat(scope);
    setPending(null);
    setRunOptions(undefined);
    resetChatSession();
    setDrawerState('minimized');
    setChatHistory(undefined);
    setUserInput('');
    setFileContextInfo('');
    navigate('/chat');
  };
  const handleNewChat = () => beginChat(folderFilter === 'all'
    ? { kind: 'public' }
    : { kind: 'folder', folderId: folderFilter });
  const openBranch = (id: number, draft: string) => {
    if (selectedChat.current !== selectedChatId) return;
    screenshots.clear();
    side.close();
    setPending(null);
    setRunOptions(undefined);
    setFileContextInfo('');
    resetChatSession();
    draftBranch.current = { id, text: draft };
    navigate('/chat/' + id);
    void refreshChatSessions();
  };
  const backgroundHistoryChanged = () => {
    if (selectedChat.current !== selectedChatId || !selectedChatId || isLoading) return;
    void fetchHistory(1, String(selectedChatId));
    void refreshChatSessions();
  };
  const chooseSkills = (skills: SelectedSkill[], fresh: boolean) => {
    if (fresh) {
      if ((userInput.trim() || screenshots.attachments.length || runOptions)
        && !window.confirm('Start a new chat with memory off? This discards the unsent message, attachments and one-turn run options.')) return;
      beginChat({ kind: 'disabled' });
    }
    setPending({ target: fresh ? null : selectedChatId, skills });
    setLibraryOpen(false);
  };
  const removeSkill = (id: string) => setPending(previous => previous
    ? { ...previous, skills: previous.skills.filter(item => item.skill_id !== id) }
    : null);
  const deleteChat = async (session: ChatSessionListItem) => {
    setOpenChatMenuId(null);
    if (!window.confirm(`Delete “${session.name}” and its saved screenshots, goals and memories? Saved skills keep their instructions and lose the source link. This cannot be undone.`)) return;
    setDeletingChatId(session.id);
    setDeleteError('');
    try {
      const response = await fetch(`/agent/chat_sessions/${session.id}`, { method: 'DELETE' });
      if (!response.ok) throw new Error();
      if (selectedChat.current === session.id) handleNewChat();
      const titles = { ...chatTitles };
      delete titles[String(session.id)];
      setChatTitles(titles);
      try {
        window.localStorage.setItem(profileStorageKey(CHAT_TITLES_STORAGE_KEY), JSON.stringify(titles));
      } catch {
        setDeleteError('Chat deleted. Could not remove the cached chat name.');
      }
      await Promise.all([refreshChatSessions(), refreshFolders()]);
    } catch {
      setDeleteError('Could not delete this chat. Please try again.');
    } finally {
      setDeletingChatId(null);
    }
  };

  const startEditingChatTitle = (session: ChatSessionListItem) => {
    setOpenChatMenuId(null);
    setEditingChatId(session.id);
    setChatTitleDraft(session.name);
    setChatTitleError('');
  };

  const cancelEditingChatTitle = () => {
    setEditingChatId(null);
    setChatTitleDraft('');
    setChatTitleError('');
  };

  const saveChatTitle = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (editingChatId === null) return;

    const normalizedTitle = chatTitleDraft.trim();
    if (!normalizedTitle) {
      setChatTitleError('Enter a name for this chat.');
      return;
    }

    const nextTitles = { ...chatTitles, [String(editingChatId)]: normalizedTitle };
    try {
      window.localStorage.setItem(profileStorageKey(CHAT_TITLES_STORAGE_KEY), JSON.stringify(nextTitles));
      setChatTitles(nextTitles);
      cancelEditingChatTitle();
    } catch {
      setChatTitleError('Unable to save this chat name locally.');
    }
  };

  const saveFolder = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = folderNameDraft.trim();
    if (!name) {
      setFolderCreateError('Enter a folder name.');
      return;
    }
    try {
      const folder = await createFolder(name);
      setFolderNameDraft('');
      setFolderCreateError('');
      setIsCreatingFolder(false);
      setFolderFilter(folder.folder_id);
    } catch (folderError) {
      setFolderCreateError(
        folderError instanceof Error ? folderError.message : 'Could not create folder.',
      );
    }
  };

  const saveFolderRename = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (editingFolderId === null || !folderRenameDraft.trim()) return;
    try {
      await renameFolder(editingFolderId, folderRenameDraft.trim());
      setEditingFolderId(null);
      setFolderRenameDraft('');
      setFolderCreateError('');
    } catch (folderError) {
      setFolderCreateError(
        folderError instanceof Error ? folderError.message : 'Could not rename folder.',
      );
    }
  };

  const removeFolder = async (folderId: number) => {
    try {
      await deleteFolder(folderId);
      await refreshChatSessions();
      setFolderFilter('all');
      setConfirmDeleteFolderId(null);
      setFolderCreateError('');
    } catch (folderError) {
      setFolderCreateError(
        folderError instanceof Error ? folderError.message : 'Could not delete folder.',
      );
    }
  };

  const changeMemoryScope = async (scope: MemoryScope) => {
    const updated = await setScope(scope);
    if (updated && selectedChatId !== null) {
      await refreshChatSessions();
    }
  };

  const moveChatToFolder = async (
    session: ChatSessionListItem,
    folderId: number | null,
  ) => {
    setOpenChatMenuId(null);
    if (session.folderId === folderId) return;

    const destination = folderId === null
      ? null
      : folders.find(folder => folder.folder_id === folderId) ?? null;
    const confirmed = window.confirm(
      destination
        ? `Move "${session.name}" to "${destination.name}"? While memory is enabled, this chat's existing summary and future saved memory will be available to other chats in this folder.`
        : `Remove "${session.name}" from its folder? If memory is enabled, its saved memory will stop contributing to the folder and remain available only in this chat.`,
    );
    if (!confirmed) return;

    setMovingChatId(session.id);
    try {
      const updated = await setChatFolder(session.id, folderId);
      if (updated) {
        await refreshChatSessions();
      }
    } finally {
      setMovingChatId(null);
    }
  };

  const manageFolders = () => {
    if (memorySettings.folder_id !== null) {
      setFolderFilter(memorySettings.folder_id);
    }
    setDrawerState('expanded');
  };

  const moveChatMenuFocus = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Tab') {
      setOpenChatMenuId(null);
      return;
    }
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const items = Array.from(
      event.currentTarget.querySelectorAll<HTMLButtonElement>('button:not(:disabled)'),
    );
    if (items.length === 0) return;
    const currentIndex = items.indexOf(document.activeElement as HTMLButtonElement);
    let nextIndex = currentIndex;
    if (event.key === 'Home') nextIndex = 0;
    if (event.key === 'End') nextIndex = items.length - 1;
    if (event.key === 'ArrowDown') nextIndex = (currentIndex + 1 + items.length) % items.length;
    if (event.key === 'ArrowUp') {
      nextIndex = (currentIndex - 1 + items.length) % items.length;
    }
    items[nextIndex].focus();
  };

  const searchQuery = chatSearch.trim().toLowerCase();
  const selectedFolder = folderFilter === 'all'
    ? null
    : folders.find(folder => folder.folder_id === folderFilter) ?? null;
  const filteredChatSessionLinks = chatSessionLinks.filter((session) => (
    (folderFilter === 'all' || session.folderId === folderFilter)
    && (!searchQuery || session.name.toLowerCase().includes(searchQuery))
  ));
  const sessionCountLabel = `${chatSessionLinks.length} ${chatSessionLinks.length === 1 ? 'chat' : 'chats'}`;
  const activeTurnBelongsToCurrentChat = activeTurn && turnBelongsToChatSelection(
    activeTurn,
    routeChatId,
    state_chat_id,
  );
  const activeTurnAlreadyPersisted = Boolean(
    activeTurn?.run_id &&
    (chatHistory?.chatHistory ?? []).some((turn) => turn.run_id === activeTurn.run_id)
  );
  const displayedHistory = useMemo<ChatPair[]>(
    () => activeTurnBelongsToCurrentChat && !activeTurnAlreadyPersisted
      ? [
          ...(chatHistory?.chatHistory ?? []),
          {
            run_id: activeTurn!.run_id,
            user: activeTurn!.prompt,
            ai: activeTurn!.message,
            status: activeTurn!.status,
            model_load: activeTurn!.model_load,
            tool_calls: activeTurn!.tool_calls,
            artifacts: activeTurn!.artifacts,
            orchestration: activeTurn!.orchestration,
            instructions: activeTurn!.instructions,
          },
        ]
      : (chatHistory?.chatHistory ?? []),
    [
      activeTurn,
      activeTurnAlreadyPersisted,
      activeTurnBelongsToCurrentChat,
      chatHistory?.chatHistory,
    ],
  );

  useLayoutEffect(() => {
    const container = chatContainerRef.current;
    if (!container) return;
    const snapshot = historyScrollSnapshot.current;
    if (snapshot) {
      const anchor = container.querySelectorAll<HTMLElement>('.chat-turn')[snapshot.index];
      if (anchor) {
        container.scrollTop += anchor.getBoundingClientRect().top
          - container.getBoundingClientRect().top - snapshot.offset;
      }
      historyScrollSnapshot.current = null;
    } else if (followLatestRef.current) {
      container.scrollTop = container.scrollHeight;
    }
  }, [chatContainerRef, displayedHistory, isLoading]);

  useEffect(() => {
    if (!searchTarget || String(searchTarget.chat_id) !== chatId) return;
    if (historyLoadFailed) {
      setSearchTarget(null);
      return;
    }
    if (loadedHistoryChat.current !== chatId || !chatHistory || isLoadingHistory) return;
    const offset = searchTarget.turn_index - firstLoadedTurn.current;
    if (offset < 0 && hasMore) {
      void fetchHistory(page + 1, chatId);
      return;
    }
    // A chat may have changed between resolving a citation and loading its page.
    const pair = chatHistory.chatHistory[offset];
    if (searchTarget.turn_id !== undefined && (
      (searchTarget.turn_id && pair?.turn_id !== searchTarget.turn_id)
      || !pair?.[searchTarget.role]?.includes(searchTarget.snippet.replace(/^…|…$/g, ''))
    )) {
      setMissingSearchMessage(true);
      setSearchTarget(null);
      return;
    }
    const turn = chatContainerRef.current?.querySelectorAll('.chat-turn')[offset];
    const message = turn?.querySelector<HTMLElement>(`.chat-message-${searchTarget.role}`);
    if (message) {
      followLatestRef.current = false;
      message.tabIndex = -1;
      message.focus({ preventScroll: true });
      message.scrollIntoView({ block: 'center' });
    } else {
      setMissingSearchMessage(true);
    }
    setSearchTarget(null);
  }, [chatId, chatContainerRef, chatHistory, fetchHistory, hasMore, historyLoadFailed, isLoadingHistory, page, searchTarget]);

  const handleToolApproval = useCallback(async (
    runId: string,
    callId: string,
    decision: ToolApprovalDecision,
  ) => {
    const response = await fetch(`/agent/runs/${encodeURIComponent(runId)}/tool_approval`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ call_id: callId, decision }),
    });
    if (!response.ok) {
      if (response.status === 422) {
        const error = new Error('Choose an invocation-only approval decision.');
        error.name = 'ApprovalDecisionRejected';
        throw error;
      }
      if (response.status === 404) {
        const error = new Error('This approval is no longer pending.');
        error.name = 'ApprovalUnavailable';
        throw error;
      }
      throw new Error(`Tool approval failed (${response.status})`);
    }
  }, []);

  const activeWorkspaceChatId = routeChatId ?? state_chat_id ?? null;
  const {
    workspaceRoot,
    workspaceFiles,
    changeWorkspaceRoot: handleWorkspaceRootChange,
    searchWorkspaceFiles,
    refreshWorkspaceFiles,
  } = useChatWorkspace(activeWorkspaceChatId);

  const lastWorkspaceRefreshRunRef = useRef<string | null>(null);
  useEffect(() => {
    if (isLoading || !workspaceRoot || displayedHistory.length === 0) return;
    const lastTurn = displayedHistory[displayedHistory.length - 1];
    const runKey = lastTurn?.run_id ?? null;
    if (!runKey || lastWorkspaceRefreshRunRef.current === runKey) return;
    const mutatedWorkspace = (lastTurn.tool_calls ?? []).some(
      (call) =>
        call.status === 'succeeded'
        && (call.name === 'workspace.write_file' || call.name === 'workspace.edit_file'),
    );
    if (mutatedWorkspace) {
      lastWorkspaceRefreshRunRef.current = runKey;
      refreshWorkspaceFiles();
    }
  }, [displayedHistory, isLoading, refreshWorkspaceFiles, workspaceRoot]);

  const handleRevertToolCall = useCallback(async (
    runId: string,
    callId: string,
    force = false,
  ) => {
    const response = await fetch(`/agent/runs/${encodeURIComponent(runId)}/revert`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ call_id: callId, force }),
    });
    if (!response.ok) {
      let detail = `Revert failed (${response.status})`;
      try {
        const body = await response.json();
        if (typeof body?.detail === 'string') detail = body.detail;
      } catch {
        // Use fallback status text.
      }
      const error = new Error(detail);
      if (response.status === 409) error.name = 'RevertConflict';
      throw error;
    }
    refreshWorkspaceFiles();
  }, [refreshWorkspaceFiles]);

  return (
    <div role="group" aria-label="Chat workspace" className={`ChatContainer chat-drawer-${chatDrawerState}${hasChatScrollbar ? ' chat-scrollbar-visible' : ''}`}>
      {libraryOpen && <SkillLibrary
        chatId={selectedChatId}
        turns={chatHistory?.chatHistory ?? []}
        selection={selectedSkills}
        onEarlier={chatId && hasMore ? () => void fetchHistory(page + 1, chatId) : undefined}
        loadingEarlier={isLoadingHistory}
        eligible={!isMemoryLoading && !waitingForHistory && !memoryError && memorySettings.memory_enabled
          && memorySettings.memory_mode === 'public' && memorySettings.folder_id === null
          && historyPrivacy?.localOnly === false}
        onChoose={chooseSkills}
        onUnavailable={removeSkill}
        onOpenSource={target => { setLibraryOpen(false); openSource(target); }}
        onClose={() => setLibraryOpen(false)}
      />}
      {failureKey && dismissedFailure !== failureKey && modelFailureStatus && (
        <ModelLoadFailureModal
          status={modelFailureStatus}
          modelName={configuredLocalArtifact?.display_name || modelFailureStatus.model_id}
          onClose={closeModelFailure}
          onRetry={retryModelFailure}
        />
      )}
      <section className="ChatContent">
        <div className="chat-stage">
          <div className="chat-transcript-layer" aria-hidden={chatDrawerState === 'expanded'}>
            <div className="chat-history-scroll" ref={chatContainerRef} role="region" aria-label="Conversation history">
              <ChatTextArea
                chatHistory={displayedHistory}
                chatId={selectedChatId}
                onReuseImage={creationMode === 'text' && !isLoading && !screenshots.busy && !deletingCurrentChat
                  ? screenshots.reuse : undefined}
                onOpenSource={openSource}
                isLoading={isLoading}
                onToolApproval={handleToolApproval}
                onRevertToolCall={handleRevertToolCall}
              />
            </div>
            {showJumpToLatest && chatDrawerState !== 'expanded' && (
              <button type="button" className="button chat-jump-latest" onClick={jumpToLatest}>
                Jump to latest
              </button>
            )}
          </div>

          <aside
            className={`ChatSidebar stage-panel chat-library-panel-host stage-panel-${chatDrawerState}${hasChatDrawerScrollbar ? ' stage-panel-scrollbar-visible' : ''}`}
            aria-label="Chat sessions"
            data-state={chatDrawerState}
          >
            <div className="stage-panel-surface" role="group" aria-label="Session controls" ref={chatDrawerScrollRef}>
              {chatDrawerState === 'minimized' ? (
                <div className="chat-minimized-controls stage-panel-compact-controls" aria-label="Chat shortcuts">
                  <button className="button chat-minimized-new-button stage-panel-primary-button" type="button" onClick={handleNewChat} aria-label="New chat" title="New chat">
                    <span>New Chat</span>
                    <StagePanelIcon name="plus" />
                  </button>
                  <ChatMemoryControls
                    compact
                    settings={memorySettings}
                    folders={folders}
                    loading={isMemoryLoading}
                    disabled={isLoading}
                    error={memoryError}
                    onScopeChange={scope => void changeMemoryScope(scope)}
                    onManageFolders={manageFolders}
                  />
                  <ChatPrivacyControls
                    compact
                    privacyMode={activePrivacyMode}
                    memoryEnabled={memorySettings.memory_enabled}
                    loading={isPrivacyUpdating}
                    disabled={isLoading}
                    error={privacyError}
                    onPrivacyModeChange={mode => void handlePrivacyModeChange(mode)}
                    onEnableIncognito={() => void handleEnableIncognito()}
                  />
                  <button
                    className="chat-minimized-open-button stage-panel-open-button"
                    type="button"
                    onClick={() => setDrawerState('expanded')}
                    aria-label="Expand chat history"
                    aria-expanded={false}
                    title="Expand chat history"
                  >
                    <StagePanelIcon name="maximize" />
                  </button>
                </div>
              ) : (
                <div className="chat-drawer-panel stage-panel-content">
                  <div className="stage-panel-content-column">
                    <header className="chat-drawer-header stage-panel-header">
                      <div>
                        <p className="section-eyebrow">Threads</p>
                        <h2>Chats</h2>
                      </div>
                      <button className="icon-action" type="button" onClick={() => setDrawerState('minimized')} aria-label="Close chat history" title="Close chat history">
                        <StagePanelIcon name="close" />
                      </button>
                    </header>

                    <div className="chat-new-toolbar">
                      <button className="button chat-new-button" type="button" onClick={handleNewChat}>
                        <StagePanelIcon name="plus" />
                        <span>New Chat</span>
                      </button>
                      <ChatMemoryControls
                        settings={memorySettings}
                        folders={folders}
                        loading={isMemoryLoading}
                        disabled={isLoading}
                        error={memoryError}
                        onScopeChange={scope => void changeMemoryScope(scope)}
                      />
                      <ChatPrivacyControls
                        privacyMode={activePrivacyMode}
                        memoryEnabled={memorySettings.memory_enabled}
                        loading={isPrivacyUpdating}
                        disabled={isLoading}
                        error={privacyError}
                        onPrivacyModeChange={mode => void handlePrivacyModeChange(mode)}
                        onEnableIncognito={() => void handleEnableIncognito()}
                      />
                    </div>

                    <label className="chat-search" htmlFor="chat-session-search">
                      <StagePanelIcon name="search" />
                      <input
                        id="chat-session-search"
                        value={chatSearch}
                        onChange={(event) => setChatSearch(event.target.value)}
                        placeholder="Search chats"
                        maxLength={200}
                        autoFocus
                      />
                    </label>

                    <section className="chat-folder-summary" aria-label="Chat folders">
                      <button
                        className={`chat-folder-row${folderFilter === 'all' ? ' is-selected' : ''}`}
                        type="button"
                        onClick={() => setFolderFilter('all')}
                      >
                        <span className="chat-folder-icon">
                          <StagePanelIcon name="folder" />
                        </span>
                        <span>
                          <strong>All chats</strong>
                          <small>{sessionCountLabel}</small>
                        </span>
                      </button>
                      {folders.map(folder => (
                        <button
                          className={`chat-folder-row folder-${folder.color}${folderFilter === folder.folder_id ? ' is-selected' : ''}`}
                          type="button"
                          key={folder.folder_id}
                          onClick={() => setFolderFilter(folder.folder_id)}
                        >
                          <span className="chat-folder-icon">
                            <StagePanelIcon name="folder" />
                          </span>
                          <span>
                            <strong>{folder.name}</strong>
                            <small>{folder.chat_count} {folder.chat_count === 1 ? 'chat' : 'chats'} · Private</small>
                          </span>
                        </button>
                      ))}
                      {isCreatingFolder ? (
                        <form className="chat-folder-create-form" onSubmit={saveFolder}>
                          <input
                            aria-label="Folder name"
                            value={folderNameDraft}
                            onChange={event => setFolderNameDraft(event.target.value)}
                            placeholder="Folder name"
                            maxLength={120}
                            autoFocus
                          />
                          <button className="icon-action" type="submit" aria-label="Save folder">
                            <StagePanelIcon name="check" />
                          </button>
                          <button
                            className="icon-action"
                            type="button"
                            aria-label="Cancel folder"
                            onClick={() => {
                              setIsCreatingFolder(false);
                              setFolderNameDraft('');
                              setFolderCreateError('');
                            }}
                          >
                            <StagePanelIcon name="close" />
                          </button>
                          {folderCreateError && <span className="chat-title-error" role="alert">{folderCreateError}</span>}
                        </form>
                      ) : (
                        <button
                          className="chat-folder-add"
                          type="button"
                          onClick={() => setIsCreatingFolder(true)}
                        >
                          <StagePanelIcon name="plus" />
                          New private folder
                        </button>
                      )}
                    </section>

                    {selectedFolder && (
                      <section className="chat-folder-memory-preview" aria-label={`${selectedFolder.name} folder details`}>
                        <div className="chat-folder-detail-header">
                          <span>Private folder</span>
                          <span className="chat-folder-detail-actions">
                            <button
                              type="button"
                              aria-label={`Rename ${selectedFolder.name} folder`}
                              onClick={() => {
                                setEditingFolderId(selectedFolder.folder_id);
                                setFolderRenameDraft(selectedFolder.name);
                              }}
                            >
                              <StagePanelIcon name="edit" />
                            </button>
                            <button
                              type="button"
                              aria-label={`Delete ${selectedFolder.name} folder`}
                              onClick={() => setConfirmDeleteFolderId(selectedFolder.folder_id)}
                            >
                              <StagePanelIcon name="close" />
                            </button>
                          </span>
                        </div>
                        {editingFolderId === selectedFolder.folder_id && (
                          <form className="chat-folder-rename-form" onSubmit={saveFolderRename}>
                            <input
                              aria-label="Rename folder"
                              value={folderRenameDraft}
                              onChange={event => setFolderRenameDraft(event.target.value)}
                              autoFocus
                            />
                            <button type="submit" aria-label="Save folder name">
                              <StagePanelIcon name="check" />
                            </button>
                          </form>
                        )}
                        {confirmDeleteFolderId === selectedFolder.folder_id && (
                          <div className="chat-folder-delete-confirm" role="alert">
                            <p>Chats stay private and become unfiled. Shared folder facts and the folder summary will be deleted.</p>
                            <button type="button" onClick={() => setConfirmDeleteFolderId(null)}>Cancel</button>
                            <button
                              className="is-danger"
                              type="button"
                              onClick={() => void removeFolder(selectedFolder.folder_id)}
                            >
                              Delete folder
                            </button>
                          </div>
                        )}
                        {selectedFolder.summary ? (
                          <p>{selectedFolder.summary}</p>
                        ) : (
                          <p>No folder summary yet. Complete a chat here to create one.</p>
                        )}
                      </section>
                    )}

                    <MemoryExplorer
                      onOpenSource={openSource}
                      scope={selectedFolder ? 'folder' : 'user'}
                      folderId={selectedFolder?.folder_id ?? null}
                    />

                    {searchQuery && <ChatMessageSearch key={JSON.stringify([chatSearch.trim(), folderFilter])}
                      query={chatSearch.trim()} folder={folderFilter} titles={chatTitles} onOpen={openSource} />}
                    <div className="chat-drawer-section-title">
                      <span>{searchQuery ? 'Matching chat titles' : 'Recent chats'}</span>
                    </div>

                    {deleteError && <div className="chat-title-error" role="alert">{deleteError}</div>}
                    {filteredChatSessionLinks.length > 0 ? (
                      <div className="chat-session-list" role="list" aria-label="Recent chats">
                        {filteredChatSessionLinks.map((session, index) => {
                          const isLast = filteredChatSessionLinks.length === index + 1;
                          const isEditing = editingChatId === session.id;
                          return (
                            <div
                              className={`chat-session-row${isEditing ? ' editing' : ''}`}
                              role="listitem"
                              ref={isLast ? lastItemRef : undefined}
                              key={session.id}
                            >
                              {isEditing ? (
                                <form className="chat-title-edit-form" onSubmit={saveChatTitle}>
                                  <input
                                    className="chat-title-input"
                                    aria-label="Chat name"
                                    value={chatTitleDraft}
                                    onChange={(event) => setChatTitleDraft(event.target.value)}
                                    onKeyDown={(event) => {
                                      if (event.key === 'Escape') {
                                        event.preventDefault();
                                        cancelEditingChatTitle();
                                      }
                                    }}
                                    maxLength={120}
                                    autoFocus
                                  />
                                  <button className="icon-action" type="submit" aria-label="Save chat name" title="Save chat name">
                                    <StagePanelIcon name="check" />
                                  </button>
                                  <button className="icon-action" type="button" onClick={cancelEditingChatTitle} aria-label="Cancel renaming" title="Cancel">
                                    <StagePanelIcon name="close" />
                                  </button>
                                  {chatTitleError && <span className="chat-title-error" role="alert">{chatTitleError}</span>}
                                </form>
                              ) : (
                                <>
                                  <NavLink
                                    to={session.link}
                                    className="list-link chat-session-link"
                                    onClick={() => setDrawerState('minimized')}
                                  >
                                    <span className="chat-history-item">{session.name}</span>
                                    <span className="chat-session-meta">
                                      {!session.memoryEnabled
                                        ? 'Memory off'
                                        : session.folderId !== null
                                          ? folders.find(folder => folder.folder_id === session.folderId)?.name || 'Private folder'
                                          : session.memoryMode === 'private' ? 'Private' : 'Global memory'}
                                    </span>
                                  </NavLink>
                                  <div
                                    className="chat-session-menu-host"
                                    ref={openChatMenuId === session.id ? chatMenuHostRef : undefined}
                                  >
                                    <button
                                      className="chat-session-edit-button"
                                      type="button"
                                      onClick={(event) => {
                                        chatMenuTriggerRef.current = event.currentTarget;
                                        setOpenChatMenuId(
                                          openChatMenuId === session.id ? null : session.id,
                                        );
                                      }}
                                      aria-label={`Chat options for ${session.name}`}
                                      aria-haspopup="menu"
                                      aria-expanded={openChatMenuId === session.id}
                                      title="Chat options"
                                    >
                                      <StagePanelIcon name="more" />
                                    </button>
                                    {openChatMenuId === session.id && (
                                      <div
                                        className="chat-session-row-menu"
                                        role="menu"
                                        aria-label={`${session.name} options`}
                                        onKeyDown={moveChatMenuFocus}
                                      >
                                        <button
                                          type="button"
                                          role="menuitem"
                                          onClick={() => startEditingChatTitle(session)}
                                        >
                                          <StagePanelIcon name="edit" />
                                          <span>Rename</span>
                                        </button>
                                        <span className="chat-session-row-menu-label">Move to</span>
                                        <button
                                          type="button"
                                          role="menuitemradio"
                                          aria-checked={session.folderId === null}
                                          disabled={movingChatId === session.id}
                                          onClick={() => void moveChatToFolder(session, null)}
                                        >
                                          <span className="chat-session-menu-check" aria-hidden="true">
                                            {session.folderId === null ? '✓' : ''}
                                          </span>
                                          <span>No folder</span>
                                        </button>
                                        {folders.map(folder => (
                                          <button
                                            type="button"
                                            role="menuitemradio"
                                            aria-checked={session.folderId === folder.folder_id}
                                            disabled={movingChatId === session.id}
                                            onClick={() => void moveChatToFolder(session, folder.folder_id)}
                                            key={folder.folder_id}
                                          >
                                            <span className="chat-session-menu-check" aria-hidden="true">
                                              {session.folderId === folder.folder_id ? '✓' : ''}
                                            </span>
                                            <span>{folder.name}</span>
                                          </button>
                                        ))}
                                        <button type="button" role="menuitem"
                                          disabled={deletingChatId !== null || movingChatId === session.id
                                            || isLoading || screenshots.busy}
                                          onClick={() => void deleteChat(session)}>
                                          <StagePanelIcon name="close" />
                                          <span>Delete chat</span>
                                        </button>
                                      </div>
                                    )}
                                  </div>
                                </>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <div className="chat-sessions-empty">
                        <strong>{searchQuery ? 'No matching chats' : 'No chats yet'}</strong>
                        <span>{searchQuery ? 'Try a different search.' : 'Start a new conversation to build your local chat history.'}</span>
                      </div>
                    )}

                    {isChatSessionLoading && <div className="notice">Loading sessions...</div>}
                  </div>
                </div>
              )}
            </div>
          </aside>

          {missingSearchMessage && <p role="status">The matching message is no longer available.</p>}
          {chatDrawerState === 'minimized' && side.panel}
          <div className="chat-composer-dock" aria-hidden={chatDrawerState === 'expanded'}>
            <div className="media-actions creation-mode" role="group" aria-label="Create">
              {(['text', 'image', 'video'] as const).map(mode => (
                <button
                  key={mode}
                  type="button"
                  disabled={(isLoading || screenshots.busy) && mode !== 'text'}
                  aria-pressed={creationMode === mode}
                  onClick={() => setCreationMode(mode)}
                >
                  {mode[0].toUpperCase() + mode.slice(1)}
                </button>
              ))}
              <button
                type="button"
                ref={side.trigger}
                aria-expanded={side.isOpen}
                title="Ask a temporary question (/btw)"
                disabled={sideDisabled}
                onClick={() => side.open(displayedHistory)}
              >
                Side chat
              </button>
              {creationMode === 'text' && <>
                <button type="button" aria-haspopup="dialog" aria-expanded={libraryOpen}
                  disabled={isLoading || screenshots.busy || isProcessingFiles || deletingCurrentChat}
                  onClick={() => setLibraryOpen(true)}>Skills</button>
                <TurnOptions value={runOptions} onChange={setRunOptions}
                  disabled={isLoading || screenshots.busy || isProcessingFiles || deletingCurrentChat} />
                {!!selectedChatId && !waitingForHistory && !deletingCurrentChat && <SessionTools
                  key={selectedChatId}
                  chatId={selectedChatId}
                  turns={chatHistory?.chatHistory ?? []}
                  first={firstLoadedTurn.current}
                  onEarlier={chatId && hasMore ? () => void fetchHistory(page + 1, chatId) : undefined}
                  loadingEarlier={isLoadingHistory}
                  running={isLoading || screenshots.busy || isProcessingFiles}
                  model={userSettings?.default_agent_type === 'online'
                    ? userSettings.default_online_provider + ' · ' + userSettings.default_online_model
                    : userSettings?.default_local_model || 'the selected model'}
                  composerText={userInput}
                  unsent={!!(userInput.trim() || screenshots.attachments.length || runOptions || selectedSkills.length)}
                  onHistoryChange={backgroundHistoryChanged}
                  onBlock={setSessionBlock}
                  onBranch={openBranch}
                />}
              </>}
              {selectedChatId && !isLoading && creationMode === 'text' && !side.isOpen &&
                <NavLink to={'/agents?chat=' + selectedChatId + '#review'}>Review</NavLink>}
              <NavLink to="/media">Gallery</NavLink>
              {creationMode === 'text' && <ScreenshotPicker draft={screenshots} disabled={isLoading || deletingCurrentChat} />}
            </div>
            {creationMode !== 'text' ? (
              <MediaComposer
                key={creationMode + selectedChatId}
                kind={creationMode}
                defaults={userSettings}
                chatId={selectedChatId ?? null}
                done={id => {
                  setCreationMode('text');
                  void refreshChatSessions();
                  if (chatId === String(id)) void fetchHistory(1, String(id));
                  else navigate('/chat/' + id);
                }}
              />
            ) : <>
            {selectedSkills.length > 0 && <div className="skill-next" aria-label="Selected skills" role="group">
              <strong>Next message</strong>
              {selectedSkills.map((item, index) => <button type="button" key={item.skill_id}
                aria-label={'Remove ' + item.name} disabled={screenshots.busy || isProcessingFiles}
                onClick={() => removeSkill(item.skill_id)}>
                {index + 1}. {item.name} · v{item.revision} ×
              </button>)}
            </div>}
            {userSettings?.default_agent_type === 'local' && localArtifactsError && (
              <div className="notice notice-error chat-runtime-notice" role="alert">
                <strong>Models unavailable</strong>
                <span>{localArtifactsError}</span>
                <button
                  className="button button-secondary button-small"
                  type="button"
                  onClick={() => void refreshLocalArtifacts()}
                >
                  Retry
                </button>
              </div>
            )}

            {userSettings?.default_agent_type === 'local' && localArtifactsLoaded
              && !localArtifactsError && !configuredLocalArtifact && (
              <div className="chat-runtime-state" role="status">
                <strong>Model not installed</strong>
                <NavLink to="/models">Models</NavLink>
              </div>
            )}

            {userSettings?.default_agent_type === 'local' && configuredLocalArtifact
              && !localArtifactInstalling && configuredLocalArtifact.status !== 'installed'
              && !localArtifactFailed && !localArtifactUnsupported && (
              <div className="chat-runtime-state" role="status">
                <strong>Model not installed</strong>
                <NavLink to="/models">Models</NavLink>
              </div>
            )}

            {userSettings?.default_agent_type === 'local'
              && localArtifactFailed && (
              <div className="notice notice-error chat-runtime-notice" role="alert">
                <strong>Install failed</strong>
                {(localInstallRetryError || configuredLocalArtifact.error) && (
                  <span>{localInstallRetryError ?? configuredLocalArtifact.error}</span>
                )}
                <div>
                  <button
                    className="button button-secondary button-small"
                    type="button"
                    onClick={() => void retryLocalInstall()}
                  >
                    Retry
                  </button>
                  <NavLink className="button button-secondary button-small" to="/models">
                    Models
                  </NavLink>
                </div>
              </div>
            )}

            {fileContextInfo && (
              <div className="chat-context-info">
                {fileContextInfo}
              </div>
            )}

            <div className="ChatInputForm"
              onPaste={event => {
                const files = Array.from(event.clipboardData.files ?? []);
                if (!files.length) {
                  for (const item of Array.from(event.clipboardData.items ?? [])) {
                    const image = item.kind === 'file' && item.type.startsWith('image/') && item.getAsFile();
                    if (image) files.push(image);
                  }
                }
                if (!files.length) return;
                event.preventDefault();
                if (!isLoading) void screenshots.attach(files);
              }}
              onDragOver={event => {
                if (event.dataTransfer.types.includes('Files')) event.preventDefault();
              }}
              onDrop={event => {
                if (!event.dataTransfer.files.length) return;
                event.preventDefault();
                if (!isLoading) void screenshots.attach(Array.from(event.dataTransfer.files));
              }}
            >
              <ScreenshotDraft draft={screenshots} blocked={imagesBlocked} />
              <EnhancedChatInput
                value={userInput}
                onChange={setUserInput}
                onSubmit={handleSubmit}
                disabled={submitDisabled}
                sendDisabled={imagesBlocked}
                placeholder={isLoading ? 'Add instructions for the agent...' : localModelPlaceholder}
                modelLoading={userSettings?.default_agent_type === 'local' && localRuntimeLoading}
                onShowModelError={runtimeFailed ? () => setDismissedFailure(null) : undefined}
                submitLabel={command ? 'Ask in side chat' : isLoading ? 'Add instructions' : 'Send'}
                handleKeyDown={handleKeyDown}
                rows={3}
                sessionId={routeChatId ?? state_chat_id ?? 1}
                agentType={userSettings?.default_agent_type}
                agentSettingsLoading={userSettingsLoading}
                voiceAgentSettings={userSettings}
                memorySettings={memorySettings}
                enableVoice={!isLoading && !screenshots.busy && !screenshots.attachments.length && !selectedSkills.length && !runOptions}
                workspaceRoot={workspaceRoot}
                onWorkspaceRootChange={handleWorkspaceRootChange}
                workspaceFiles={workspaceFiles}
                onWorkspaceFileQuery={workspaceRoot ? searchWorkspaceFiles : undefined}
                secondaryAction={isLoading && (
                  <button
                    className="button chat-stop-button"
                    type="button"
                    onClick={() => void cancelGeneration()}
                    disabled={activeTurn?.status === 'cancelling'}
                    aria-label="Stop"
                    title={activeTurn?.status === 'cancelling' ? 'Stopping…' : 'Stop'}
                    aria-busy={activeTurn?.status === 'cancelling'}
                  >
                    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
                      <rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor" />
                    </svg>
                  </button>
                )}
              />
              {waitingForHistory && chatId && historyLoadFailed && (
                <p role="alert">
                  Side chat needs this chat’s history.
                  <button type="button" className="button button-small button-secondary"
                    disabled={isLoadingHistory} onClick={() => void fetchHistory(1, chatId)}>
                    Retry history
                  </button>
                </p>
              )}
              {command && waitingForHistory && !historyLoadFailed && (
                <p role="status">Loading chat history. Send your side question when it’s ready.</p>
              )}
              {command && userSettingsLoading && !waitingForHistory && (
                <p role="status">Loading settings. Send your side question when they’re ready.</p>
              )}
              {command && command.question.length > 20000 && (
                <p role="alert">Shorten the side question to 20,000 characters.</p>
              )}
              {command?.question && side.busy && (
                <p role="status">Wait for the side reply or stop it before asking again.</p>
              )}
              {steeringError && <p role="alert">{steeringError}</p>}
              {steeringStatus && <p role="status">{steeringStatus}</p>}
              {!isLoading && !command && sessionBlock && <p role="status">
                {sessionBlock === 'review'
                  ? 'Review interrupted work in Session before continuing.'
                  : 'A background turn is running. Open Session to queue a prompt or stop the task.'}
              </p>}
            </div>

            {(error || fileError) && (
              <p className="ErrorMessage">
                Error: {error || fileError}
              </p>
            )}

            {isProcessingFiles && (
              <p className="input-help">Processing file references...</p>
            )}
            </>}
          </div>
        </div>
      </section>
    </div>
  );
};

export default Chat;
