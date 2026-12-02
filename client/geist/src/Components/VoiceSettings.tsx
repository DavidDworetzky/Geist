import React, { useState } from 'react';
import useVoiceModels, {
  LanguageOption,
  STTModelInfo,
  STTProviderInfo,
  TTSModelInfo,
  TTSProviderInfo,
  UseVoiceModelsReturn,
} from '../Hooks/useVoiceModels';
import { CONVERSATION_PROVIDERS } from '../Utils/pipelineVoiceSession';
import BrandMark from './BrandMark';

export interface VoiceSelection {
  mode: 'dictation' | 'live';
  sttProvider: string;
  sttModel?: string;
  sttLanguage?: string;
  bargeInEnabled?: boolean;
  ttsProvider: string;
  ttsModel?: string;
  ttsVoice?: string;
  ttsLanguage?: string;
}

export const DEFAULT_VOICE_SELECTION: VoiceSelection = {
  mode: 'dictation',
  sttProvider: 'mms',
  sttLanguage: 'auto',
  bargeInEnabled: false,
  ttsProvider: 'openai_live',
  ttsModel: 'gpt-live-1',
  ttsVoice: 'marin',
};

export const DEFAULT_STT_LANGUAGES: LanguageOption[] = [
  { code: 'auto', display_name: 'Auto-detect' },
  { code: 'en', display_name: 'English' },
  { code: 'es', display_name: 'Spanish' },
  { code: 'fr', display_name: 'French' },
  { code: 'de', display_name: 'German' },
  { code: 'it', display_name: 'Italian' },
  { code: 'pt', display_name: 'Portuguese' },
  { code: 'ja', display_name: 'Japanese' },
  { code: 'zh', display_name: 'Chinese' },
  { code: 'ko', display_name: 'Korean' },
  { code: 'ru', display_name: 'Russian' },
  { code: 'ar', display_name: 'Arabic' },
  { code: 'hi', display_name: 'Hindi' },
  { code: 'nl', display_name: 'Dutch' },
];

const FALLBACK_STT_PROVIDERS: STTProviderInfo[] = [
  {
    provider: 'mms',
    display_name: 'Meta MMS (local)',
    type: 'local',
    default_model: 'facebook/mms-1b-all',
    runtime_ready: true,
    models: [{ id: 'facebook/mms-1b-all', display_name: 'MMS 1B (multilingual)', sample_rate: 16000, runtime_ready: true }],
  },
  {
    provider: 'whisper',
    display_name: 'OpenAI Whisper API',
    type: 'api',
    default_model: 'whisper-1',
    runtime_ready: true,
    models: [{ id: 'whisper-1', display_name: 'Whisper (OpenAI API)', sample_rate: 16000, runtime_ready: true }],
  },
];

export const modelIsReady = (model: TTSModelInfo): boolean => (
  !model.artifact
  || (
    model.artifact.supported !== false
    && model.artifact.status === 'installed'
    && model.artifact.runtime_ready === true
  )
);

export const sttModelIsReady = (model: STTModelInfo): boolean => {
  if (model.artifact) {
    return (
      model.artifact.supported !== false
      && model.artifact.status === 'installed'
      && model.artifact.runtime_ready === true
    );
  }
  return model.runtime_ready !== false;
};

/** Keep the chosen speech language only when the newly selected STT model supports it. */
export const supportedSttLanguage = (model: STTModelInfo | undefined, current: string | undefined): string => {
  const languages = model?.languages?.length ? model.languages : DEFAULT_STT_LANGUAGES;
  const wanted = current || 'auto';
  if (languages.some(language => language.code === wanted)) return wanted;
  return languages.find(language => language.code === 'auto')?.code ?? languages[0]?.code ?? 'auto';
};

/** Live chat offers speech-to-speech providers and downloadable local voices. */
export const isLiveProvider = (provider: TTSProviderInfo): boolean => (
  provider.mode === 'conversation' || provider.models.some(model => Boolean(model.artifact))
);

export const usesVoicePipeline = (selection: VoiceSelection): boolean => (
  selection.mode === 'live' && !CONVERSATION_PROVIDERS.has(selection.ttsProvider)
);

interface VoiceSettingsProps {
  selection: VoiceSelection;
  onChange: (selection: VoiceSelection) => void;
  disabled?: boolean;
  catalog?: UseVoiceModelsReturn;
}

const VoiceSettings: React.FC<VoiceSettingsProps> = ({ selection, onChange, disabled = false, catalog }) => {
  const [expanded, setExpanded] = useState(false);
  const localCatalog = useVoiceModels(expanded && selection.mode === 'live' && !catalog);
  const { data, loading, error } = catalog || localCatalog;
  const providers = data?.providers.filter(isLiveProvider) || [];
  const provider = providers.find(item => item.provider === selection.ttsProvider);
  const model = provider?.models.find(item => item.id === (selection.ttsModel || provider.default_model));

  const sttProviders = data?.stt_providers?.length ? data.stt_providers : FALLBACK_STT_PROVIDERS;
  const selectedSttProvider = sttProviders.find(item => item.provider === selection.sttProvider) || sttProviders[0];
  const selectedSttModel = selectedSttProvider?.models.find(
    item => item.id === (selection.sttModel || selectedSttProvider.default_model)
  ) || selectedSttProvider?.models[0];
  const sttLanguages = selectedSttModel?.languages?.length ? selectedSttModel.languages : DEFAULT_STT_LANGUAGES;

  const selectSttProvider = (providerId: string) => {
    const matchedProvider = sttProviders.find(item => item.provider === providerId);
    const matchedModel = matchedProvider?.models.find(
      m => m.id === matchedProvider.default_model && sttModelIsReady(m)
    ) || matchedProvider?.models.find(sttModelIsReady);
    if (!matchedProvider || !matchedModel) return;
    onChange({
      ...selection,
      sttProvider: matchedProvider.provider,
      sttModel: matchedModel.id,
      sttLanguage: supportedSttLanguage(matchedModel, selection.sttLanguage),
    });
  };

  const selectSttModel = (modelId: string) => {
    const matchedModel = selectedSttProvider?.models.find(item => item.id === modelId);
    onChange({
      ...selection,
      sttModel: modelId,
      sttLanguage: supportedSttLanguage(matchedModel, selection.sttLanguage),
    });
  };

  const sttControls = (
    <>
      <label className="voice-settings-field">Speech to text
        <select
          disabled={disabled}
          value={selection.sttProvider}
          onChange={event => selectSttProvider(event.target.value)}
        >
          {sttProviders.map(item => {
            const ready = item.models.some(sttModelIsReady);
            return (
              <option
                key={item.provider}
                value={item.provider}
                disabled={!ready}
              >
                {item.display_name}{ready ? '' : ' (download or runtime required)'}
              </option>
            );
          })}
        </select>
      </label>
      {selectedSttProvider && selectedSttProvider.models.length > 1 && (
        <label className="voice-settings-field">Speech model
          <select
            disabled={disabled}
            value={selection.sttModel || selectedSttProvider.default_model}
            onChange={event => selectSttModel(event.target.value)}
          >
            {selectedSttProvider.models.map(option => {
              const ready = sttModelIsReady(option);
              return (
                <option key={option.id} value={option.id} disabled={!ready}>
                  {option.display_name}{ready ? '' : ' (download or runtime required)'}
                </option>
              );
            })}
          </select>
        </label>
      )}
      {selectedSttModel && !sttModelIsReady(selectedSttModel) && (
        <div className="voice-settings-status">
          {selectedSttModel.artifact && selectedSttModel.artifact.status !== 'installed'
            ? 'Download this speech model from the Models tab first.'
            : selectedSttModel.runtime_detail || 'The selected speech-to-text runtime is not ready.'}
        </div>
      )}
      <label className="voice-settings-field">Speech language
        <select
          disabled={disabled}
          value={selection.sttLanguage || 'auto'}
          onChange={event => onChange({ ...selection, sttLanguage: event.target.value })}
        >
          {sttLanguages.map(language => (
            <option key={language.code} value={language.code}>{language.display_name}</option>
          ))}
        </select>
      </label>
    </>
  );

  const selectModel = (value: string) => {
    const selectedProvider = providers.find(item => item.models.some(m => `${item.provider}/${m.id}` === value));
    const selectedModel = selectedProvider?.models.find(item => `${selectedProvider?.provider}/${item.id}` === value);
    if (!selectedProvider || !selectedModel || !modelIsReady(selectedModel)) return;
    onChange({
      ...selection,
      ttsProvider: selectedProvider.provider,
      ttsModel: selectedModel.id,
      ttsVoice: selectedModel.voices[0]?.id,
      ttsLanguage: selectedModel.languages?.[0]?.code,
    });
  };

  return (
    <div className="voice-controls">
      <div className="voice-settings">
        <button
          type="button"
          className="voice-settings-toggle"
          disabled={disabled}
          aria-expanded={expanded}
          aria-label="Voice settings"
          onClick={() => setExpanded(value => !value)}
        >
          ⚙
        </button>
        {expanded && (
          <div className="voice-settings-panel">
            <div className="voice-settings-title">{selection.mode === 'live' ? 'Live chat' : 'Dictation'}</div>
            {selection.mode === 'dictation' ? (
              <>
                <div className="voice-settings-status">Transcribe into your message. Review it, then press Send.</div>
                {sttControls}
              </>
            ) : (
              <>
                <div className="voice-settings-status">A continuous conversation with AI-generated speech.</div>
                {provider?.description && <div className="voice-settings-status">{provider.description}</div>}
                <div className="voice-settings-status">
                  Voice tools use your active chat model and require on-screen approval.
                </div>
                {loading && <div className="voice-settings-status">Loading voice models...</div>}
                {error && <div className="voice-settings-error">{error}</div>}
                {data && (
                  <label className="voice-settings-field">Live voice model
                    <select
                      disabled={disabled}
                      value={`${selection.ttsProvider}/${selection.ttsModel || provider?.default_model || ''}`}
                      onChange={event => selectModel(event.target.value)}
                    >
                      {providers.flatMap(item => item.models.map(option => {
                        const ready = modelIsReady(option);
                        return (
                          <option
                            key={`${item.provider}/${option.id}`}
                            value={`${item.provider}/${option.id}`}
                            disabled={!ready}
                          >
                            {item.display_name} · {option.display_name}{ready ? '' : ' (download or runtime required)'}
                          </option>
                        );
                      }))}
                    </select>
                  </label>
                )}
                {model?.artifact && !modelIsReady(model) && (
                  <div className="voice-settings-status">
                    {model.artifact.status !== 'installed'
                      ? 'Download this voice model from the Models tab first.'
                      : model.artifact.runtime_detail || 'The local voice runtime is not ready.'}
                  </div>
                )}
                {usesVoicePipeline(selection) && (
                  <>
                    {sttControls}
                    <label className="voice-settings-field voice-settings-checkbox">
                      <input
                        type="checkbox"
                        disabled={disabled}
                        checked={Boolean(selection.bargeInEnabled)}
                        onChange={event => onChange({ ...selection, bargeInEnabled: event.target.checked })}
                      />
                      <span>Allow voice interruption (barge-in) — best with headphones/AEC</span>
                    </label>
                  </>
                )}
                {model && model.voices.length > 0 && (
                  <label className="voice-settings-field">Voice
                    <select
                      disabled={disabled}
                      value={selection.ttsVoice || model.voices[0]?.id}
                      onChange={event => onChange({ ...selection, ttsVoice: event.target.value })}
                    >
                      {model.voices.map(voice => <option key={voice.id} value={voice.id}>{voice.display_name}</option>)}
                    </select>
                  </label>
                )}
                {model && (model.languages?.length ?? 0) > 1 && (
                  <label className="voice-settings-field">Language
                    <select
                      disabled={disabled}
                      value={selection.ttsLanguage || model.languages[0].code}
                      onChange={event => onChange({ ...selection, ttsLanguage: event.target.value })}
                    >
                      {model.languages.map(language => (
                        <option key={language.code} value={language.code}>{language.display_name}</option>
                      ))}
                    </select>
                  </label>
                )}
              </>
            )}
          </div>
        )}
      </div>
      <button
        type="button"
        className="live-chat-toggle"
        disabled={disabled}
        aria-label="Live chat"
        title="Live chat"
        aria-pressed={selection.mode === 'live'}
        onClick={() => onChange({ ...selection, mode: selection.mode === 'live' ? 'dictation' : 'live' })}
      >
        <BrandMark />
      </button>
    </div>
  );
};

export default VoiceSettings;
