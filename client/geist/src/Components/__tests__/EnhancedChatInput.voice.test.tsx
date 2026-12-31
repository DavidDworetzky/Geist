import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import EnhancedChatInput from '../EnhancedChatInput';
import useVoiceChat from '../../Hooks/useVoiceChat';

jest.mock('../../Hooks/useVoiceChat');
const mockVoiceModels = jest.fn();
jest.mock('../../Hooks/useVoiceModels', () => () => mockVoiceModels());
jest.mock('../BrandMark', () => () => <span>Brand</span>);
const voice = useVoiceChat as jest.Mock;

beforeEach(() => {
  localStorage.clear();
  mockVoiceModels.mockReturnValue({ data: null, loading: false, error: null });
  voice.mockReturnValue({ isRecording: false, isProcessing: false, partialTranscript: '', assistantText: '', status: '', audioLevel: 0, toggleRecording: jest.fn() });
});

it('appends dictation to the draft and waits for explicit Send', () => {
  const onChange = jest.fn();
  const onSubmit = jest.fn();
  render(<EnhancedChatInput value="Existing draft" onChange={onChange} onSubmit={onSubmit} />);
  voice.mock.calls.at(-1)[0].onTranscriptFinal('new words');
  expect(onChange).toHaveBeenCalledWith('Existing draft new words');
  expect(onSubmit).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Send', exact: true }));
  expect(onSubmit).toHaveBeenCalledWith('Existing draft');
});

it('live chat replaces the composer and restores the unsent draft on return', () => {
  render(<EnhancedChatInput value="Keep this draft" onChange={jest.fn()} onSubmit={jest.fn()} />);
  fireEvent.click(screen.getByRole('button', { name: 'Live chat', exact: true }));
  expect(screen.queryByRole('textbox')).not.toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Send', exact: true })).not.toBeInTheDocument();
  expect(screen.getByLabelText('Live voice conversation')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Live chat', exact: true }));
  expect(screen.getByRole('textbox')).toHaveValue('Keep this draft');
});

it('Enter cannot submit a half-transcribed message', () => {
  voice.mockReturnValue({ ...voice(), isProcessing: true });
  const onSubmit = jest.fn();
  const handleKeyDown = jest.fn();
  render(<EnhancedChatInput value="Partial draft" onChange={jest.fn()} onSubmit={onSubmit} handleKeyDown={handleKeyDown} />);
  fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
  expect(onSubmit).not.toHaveBeenCalled();
  expect(handleKeyDown).not.toHaveBeenCalled();
});


it('live voice is available when the normal text model is not installed', () => {
  render(<EnhancedChatInput disabled value="" onChange={jest.fn()} onSubmit={jest.fn()} />);
  fireEvent.click(screen.getByRole('button', { name: 'Live chat', exact: true }));
  expect(screen.getByRole('button', { name: 'Start voice call', exact: true })).toBeEnabled();
});

const kokoroCatalog = {
  default_provider: 'kokoro',
  providers: [{
    provider: 'kokoro',
    display_name: 'Vera',
    type: 'local',
    default_model: 'hexgrad/Kokoro-82M',
    models: [{
      id: 'hexgrad/Kokoro-82M',
      display_name: 'Vera · Kokoro 82M',
      sample_rate: 24000,
      voices: [{ id: 'af_heart', display_name: 'Vera' }],
      languages: [{ code: 'a', display_name: 'English (US)' }],
      artifact: { id: 'kokoro-82m-bf16-mlx', status: 'installed', supported: true, runtime_ready: true },
    }],
  }],
};

function selectPipelineVoice() {
  mockVoiceModels.mockReturnValue({ data: kokoroCatalog, loading: false, error: null });
  localStorage.setItem('geist.voice-selection.v1', JSON.stringify({
    mode: 'live', sttProvider: 'mms', ttsProvider: 'kokoro', ttsModel: 'hexgrad/Kokoro-82M',
  }));
}

it('dictation can be finished while the chat input is disabled', () => {
  const toggleRecording = jest.fn();
  voice.mockReturnValue({ ...voice(), isRecording: true, toggleRecording });
  render(<EnhancedChatInput disabled value="" onChange={jest.fn()} onSubmit={jest.fn()} />);
  const stop = screen.getByRole('button', { name: 'Finish dictation', exact: true });
  expect(stop).toBeEnabled();
  fireEvent.click(stop);
  expect(toggleRecording).toHaveBeenCalledTimes(1);
});

it('a pipeline voice call can be ended while the chat input is disabled', () => {
  selectPipelineVoice();
  const toggleRecording = jest.fn();
  voice.mockReturnValue({ ...voice(), isRecording: true, toggleRecording });
  render(<EnhancedChatInput disabled agentType="local" value="" onChange={jest.fn()} onSubmit={jest.fn()} />);
  const end = screen.getByRole('button', { name: 'End voice call', exact: true });
  expect(end).toBeEnabled();
  fireEvent.click(end);
  expect(toggleRecording).toHaveBeenCalledTimes(1);
});

it('keeps pipeline voice controls visible with a reason while chat settings load', () => {
  selectPipelineVoice();
  render(<EnhancedChatInput agentSettingsLoading value="" onChange={jest.fn()} onSubmit={jest.fn()} />);
  expect(screen.getByRole('button', { name: 'Voice chat disabled', exact: true })).toBeDisabled();
  expect(screen.getByRole('status')).toHaveTextContent('Loading your chat settings…');
});

it('explains a pipeline voice is unavailable when chat settings fail to load', () => {
  selectPipelineVoice();
  render(<EnhancedChatInput value="" onChange={jest.fn()} onSubmit={jest.fn()} />);
  expect(screen.getByRole('button', { name: 'Voice chat disabled', exact: true })).toBeDisabled();
  expect(screen.getByRole('status')).toHaveTextContent('could not be loaded');
});
