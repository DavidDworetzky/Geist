import { profileStorageKey } from '../agentProfiles';
import { useCallback, useState } from 'react';
import {
  DEFAULT_VOICE_SELECTION,
  isLiveProvider,
  modelIsReady,
  sttModelIsReady,
  VoiceSelection,
} from '../Components/VoiceSettings';
import { CONVERSATION_PROVIDERS } from '../Utils/pipelineVoiceSession';
import useVoiceModels, { VoiceModelsResponse } from './useVoiceModels';

export const VOICE_SELECTION_KEY = 'geist.voice-selection.v1';

const VALID_STT_PROVIDERS = new Set(['local_whisper', 'mms', 'whisper', 'faster_whisper', 'parakeet']);

/** Keep a saved live voice and STT choice when still installed and runnable; otherwise pick the best ready one. */
export function resolveVoiceSelection(
  catalog: VoiceModelsResponse,
  saved: VoiceSelection,
): VoiceSelection | null {
  const providers = catalog.providers.filter(isLiveProvider);
  const savedProvider = providers.find(p => p.provider === saved.ttsProvider);
  const savedModel = savedProvider?.models.find(m => (
    m.id === (saved.ttsModel || savedProvider.default_model) && modelIsReady(m)
  ));
  const provider = savedModel ? savedProvider : (
    providers.find(p => p.provider === catalog.default_provider && p.models.some(modelIsReady))
    || providers.find(p => p.models.some(modelIsReady))
  );
  const model = savedModel || provider?.models.find(m => m.id === provider.default_model && modelIsReady(m))
    || provider?.models.find(modelIsReady);
  if (!provider || !model) return null;

  let sttProvider = saved.sttProvider;
  let sttModel = saved.sttModel;
  const sttProviders = catalog.stt_providers || [];
  if (sttProviders.length > 0) {
    const savedSttProvider = sttProviders.find(p => p.provider === saved.sttProvider);
    const savedSttModel = savedSttProvider?.models.find(m => (
      m.id === (saved.sttModel || savedSttProvider.default_model) && sttModelIsReady(m)
    ));
    const resolvedSttProvider = savedSttModel ? savedSttProvider : (
      sttProviders.find(p => p.provider === catalog.default_stt_provider && p.models.some(sttModelIsReady))
      || sttProviders.find(p => p.models.some(sttModelIsReady))
    );
    const resolvedSttModel = savedSttModel
      || resolvedSttProvider?.models.find(m => m.id === resolvedSttProvider.default_model && sttModelIsReady(m))
      || resolvedSttProvider?.models.find(sttModelIsReady);
    if (resolvedSttProvider && resolvedSttModel) {
      sttProvider = resolvedSttProvider.provider;
      sttModel = resolvedSttModel.id;
    }
  }

  return {
    mode: saved.mode,
    sttProvider,
    sttModel,
    sttLanguage: saved.sttLanguage || 'auto',
    bargeInEnabled: Boolean(saved.bargeInEnabled),
    ttsProvider: provider.provider,
    ttsModel: model.id,
    ttsVoice: savedModel && model.voices.some(v => v.id === saved.ttsVoice)
      ? saved.ttsVoice : model.voices[0]?.id,
    ttsLanguage: savedModel && model.languages?.some(l => l.code === saved.ttsLanguage)
      ? saved.ttsLanguage : model.languages?.[0]?.code,
  };
}

function loadSelection(): VoiceSelection {
  let saved: Partial<VoiceSelection> | null = null;
  try {
    saved = JSON.parse(localStorage.getItem(profileStorageKey(VOICE_SELECTION_KEY)) || 'null');
  } catch {
    saved = null;
  }
  const sttProvider = saved?.sttProvider && VALID_STT_PROVIDERS.has(saved.sttProvider)
    ? saved.sttProvider
    : 'mms';
  return {
    ...DEFAULT_VOICE_SELECTION,
    ...saved,
    mode: saved?.mode === 'live' ? 'live' : 'dictation',
    sttProvider,
    sttLanguage: typeof saved?.sttLanguage === 'string' && saved.sttLanguage ? saved.sttLanguage : 'auto',
    bargeInEnabled: Boolean(saved?.bargeInEnabled),
  };
}

export default function useVoiceSelection(enabled: boolean) {
  const [saved, setSaved] = useState<VoiceSelection>(loadSelection);
  const live = saved.mode === 'live';
  const catalog = useVoiceModels(enabled && live);
  const resolved = live && catalog.data ? resolveVoiceSelection(catalog.data, saved) : null;
  const setSelection = useCallback((selection: VoiceSelection) => {
    setSaved(selection);
    try {
      localStorage.setItem(profileStorageKey(VOICE_SELECTION_KEY), JSON.stringify(selection));
    } catch {
      // Storage can be disabled in private browsers.
    }
  }, []);
  // Local voices must be confirmed installed before recording; hosted and
  // speech-to-speech providers can start while the catalog is unavailable.
  const ready = !live || (resolved
    ? !catalog.loading
    : !catalog.data && CONVERSATION_PROVIDERS.has(saved.ttsProvider));
  return { selection: resolved || saved, setSelection, catalog, ready };
}
