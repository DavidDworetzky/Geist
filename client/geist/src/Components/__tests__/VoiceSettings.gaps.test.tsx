import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import VoiceSettings, { VoiceSelection, supportedSttLanguage } from '../VoiceSettings';
import { resolveVoiceSelection } from '../../Hooks/useVoiceSelection';
import { VoiceModelsResponse } from '../../Hooks/useVoiceModels';

const catalogFixture: VoiceModelsResponse = {
  default_provider: 'kokoro',
  default_stt_provider: 'local_whisper',
  providers: [
    {
      provider: 'kokoro',
      display_name: 'Vera (Kokoro local MLX)',
      type: 'local',
      default_model: 'hexgrad/Kokoro-82M',
      models: [
        {
          id: 'hexgrad/Kokoro-82M',
          display_name: 'Vera · Kokoro 82M BF16',
          sample_rate: 24000,
          supports_streaming: true,
          streaming_mode: 'sentence_buffered_pcm',
          supports_instruction_control: false,
          supports_voice_cloning: false,
          voices: [{ id: 'af_heart', display_name: 'Vera' }],
          languages: [{ code: 'a', display_name: 'English (US)' }],
          artifact: { id: 'kokoro-82m-bf16-mlx', status: 'installed', supported: true, runtime_ready: true },
        },
      ],
    },
  ],
  stt_providers: [
    {
      provider: 'local_whisper',
      display_name: 'Whisper Large v3 Turbo (local)',
      type: 'local',
      default_model: 'openai/whisper-large-v3-turbo',
      runtime_ready: false,
      models: [
        {
          id: 'openai/whisper-large-v3-turbo',
          display_name: 'Whisper Large v3 Turbo',
          sample_rate: 16000,
          runtime_ready: false,
          artifact: {
            id: 'whisper-large-v3-turbo-transformers',
            status: 'not_installed',
            supported: true,
            runtime_ready: true,
          },
        },
      ],
    },
    {
      provider: 'mms',
      display_name: 'Meta MMS (local)',
      type: 'local',
      default_model: 'facebook/mms-1b-all',
      runtime_ready: true,
      models: [
        {
          id: 'facebook/mms-1b-all',
          display_name: 'MMS 1B (multilingual)',
          sample_rate: 16000,
          runtime_ready: true,
        },
      ],
    },
  ],
};

describe('VoiceSettings STT, language, and barge-in controls', () => {
  it('disables uninstalled local STT, changes language, and toggles barge-in', () => {
    const onChange = jest.fn();
    const selection: VoiceSelection = {
      mode: 'live',
      sttProvider: 'mms',
      sttModel: 'facebook/mms-1b-all',
      sttLanguage: 'auto',
      bargeInEnabled: false,
      ttsProvider: 'kokoro',
      ttsModel: 'hexgrad/Kokoro-82M',
      ttsVoice: 'af_heart',
    };

    render(
      <VoiceSettings
        selection={selection}
        onChange={onChange}
        catalog={{ data: catalogFixture, loading: false, error: null }}
      />
    );

    fireEvent.click(screen.getByLabelText('Voice settings'));

    const uninstalledOption = screen.getByRole('option', {
      name: /Whisper Large v3 Turbo \(local\).*download or runtime required/i,
    }) as HTMLOptionElement;
    expect(uninstalledOption.disabled).toBe(true);

    fireEvent.change(screen.getByLabelText('Speech language'), { target: { value: 'es' } });
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ sttLanguage: 'es' }));

    fireEvent.click(screen.getByLabelText(/Allow voice interruption \(barge-in\)/i));
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ bargeInEnabled: true }));
  });

  it('resolveVoiceSelection prefers installed local_whisper and preserves language + barge-in', () => {
    const installedCatalog: VoiceModelsResponse = {
      ...catalogFixture,
      stt_providers: [
        {
          ...catalogFixture.stt_providers![0],
          runtime_ready: true,
          models: [
            {
              ...catalogFixture.stt_providers![0].models[0],
              runtime_ready: true,
              artifact: {
                id: 'whisper-large-v3-turbo-transformers',
                status: 'installed',
                supported: true,
                runtime_ready: true,
              },
            },
          ],
        },
        catalogFixture.stt_providers![1],
      ],
    };

    const resolved = resolveVoiceSelection(installedCatalog, {
      mode: 'live',
      sttProvider: 'faster_whisper',
      sttLanguage: 'fr',
      bargeInEnabled: true,
      ttsProvider: 'kokoro',
      ttsModel: 'hexgrad/Kokoro-82M',
    });

    expect(resolved).toMatchObject({
      sttProvider: 'local_whisper',
      sttModel: 'openai/whisper-large-v3-turbo',
      sttLanguage: 'fr',
      bargeInEnabled: true,
    });
  });
});

describe('supportedSttLanguage', () => {
  const mms = {
    id: 'facebook/mms-1b-all',
    display_name: 'MMS',
    sample_rate: 16000,
    languages: [{ code: 'en', display_name: 'English' }, { code: 'es', display_name: 'Spanish' }],
  };

  it('keeps a language the new model supports', () => {
    expect(supportedSttLanguage(mms, 'es')).toBe('es');
  });

  it('falls back when the new model lacks the language or auto-detect', () => {
    expect(supportedSttLanguage(mms, 'ja')).toBe('en');
    expect(supportedSttLanguage(mms, 'auto')).toBe('en');
  });

  it('falls back to auto-detect for models with the default language list', () => {
    const whisper = { id: 'whisper-1', display_name: 'Whisper', sample_rate: 16000 };
    expect(supportedSttLanguage(whisper, 'tlh')).toBe('auto');
    expect(supportedSttLanguage(whisper, 'fr')).toBe('fr');
  });
});
