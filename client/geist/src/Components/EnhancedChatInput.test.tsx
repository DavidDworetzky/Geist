import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import EnhancedChatInput from './EnhancedChatInput';

jest.mock('../Hooks/useVoiceChat', () => ({
  __esModule: true,
  default: () => ({ isRecording: false, isProcessing: false, partialTranscript: '', toggleRecording: jest.fn() }),
}));

test.each([
  { key: 'Enter', isComposing: true },
  { key: 'Enter', keyCode: 229 },
  { key: 'ArrowDown', isComposing: true },
])('leaves IME keys to the browser: %j', (event) => {
  const onSubmit = jest.fn();
  const handleKeyDown = jest.fn();
  render(<EnhancedChatInput value="日本語" onChange={jest.fn()} onSubmit={onSubmit}
    handleKeyDown={handleKeyDown} enableVoice={false} />);
  expect(fireEvent.keyDown(screen.getByRole('textbox'), event)).toBe(true);
  expect(onSubmit).not.toHaveBeenCalled();
  expect(handleKeyDown).not.toHaveBeenCalled();
});

test('Enter sends after composition finishes and Shift+Enter remains a newline', () => {
  const onSubmit = jest.fn();
  render(<EnhancedChatInput value="日本語" onChange={jest.fn()} onSubmit={onSubmit} enableVoice={false} />);
  const input = screen.getByRole('textbox');
  fireEvent.compositionStart(input);
  fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
  fireEvent.compositionEnd(input);
  expect(fireEvent.keyDown(input, { key: 'Enter', shiftKey: true })).toBe(true);
  expect(onSubmit).not.toHaveBeenCalled();
  expect(fireEvent.keyDown(input, { key: 'Enter' })).toBe(false);
  expect(onSubmit).toHaveBeenCalledTimes(1);
  expect(onSubmit).toHaveBeenCalledWith('日本語');
});

test('places the badge beside unavailable text and preserves the draft through recovery', () => {
  const onChange = jest.fn();
  const onShow = jest.fn();
  const props = { value: 'Keep my draft', onChange, onSubmit: jest.fn(), enableVoice: false };
  const view = render(<EnhancedChatInput {...props} disabled onShowModelError={onShow} />);
  const badge = screen.getByRole('button', { name: 'See more…' });
  expect(screen.getByRole('textbox', { name: 'Message' }))
    .toHaveAccessibleDescription('Model unavailable See more…');
  expect(screen.getByRole('textbox', { name: 'Message' })).toBeDisabled();
  fireEvent.click(badge);
  expect(onShow).toHaveBeenCalledTimes(1);
  expect(onChange).not.toHaveBeenCalled();
  view.rerender(<EnhancedChatInput {...props} />);
  expect(screen.getByRole('textbox', { name: 'Message' })).toHaveValue('Keep my draft');
  expect(screen.queryByRole('button', { name: 'See more…' })).not.toBeInTheDocument();
});

test('supports workspace folder selection fallback and @file workspace autocomplete', async () => {
  const onChange = jest.fn();
  const onWorkspaceRootChange = jest.fn().mockResolvedValue(undefined);
  const Wrapper: React.FC = () => {
    const [draft, setDraft] = React.useState('');
    return (
      <EnhancedChatInput
        value={draft}
        onChange={(next) => {
          setDraft(next);
          onChange(next);
        }}
        onSubmit={jest.fn()}
        enableVoice={false}
        workspaceRoot="/Users/dev/project"
        onWorkspaceRootChange={onWorkspaceRootChange}
        workspaceFiles={['src/main.py', 'README.md']}
      />
    );
  };
  render(<Wrapper />);

  expect(screen.getByText(/Workspace: dev\/project/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Change folder' }));
  const pathInput = screen.getByRole('textbox', { name: 'Workspace directory path' });
  fireEvent.change(pathInput, { target: { value: '/Users/dev/other' } });
  fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
  expect(onWorkspaceRootChange).toHaveBeenCalledWith('/Users/dev/other');

  const textarea = screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement;
  fireEvent.change(textarea, { target: { value: '@src', selectionStart: 4 } });
  const suggestion = await screen.findByRole('button', { name: /@src\/main\.py/ });
  fireEvent.click(suggestion);
  expect(onChange).toHaveBeenLastCalledWith('@src/main.py ');
});

test('shows an error when clearing the workspace fails and hides unreferenceable paths', async () => {
  const onWorkspaceRootChange = jest.fn().mockRejectedValue(new Error('Operator capability is required'));
  const onChange = jest.fn();
  const Wrapper: React.FC = () => {
    const [draft, setDraft] = React.useState('');
    return (
      <EnhancedChatInput
        value={draft}
        onChange={(next) => {
          setDraft(next);
          onChange(next);
        }}
        onSubmit={jest.fn()}
        enableVoice={false}
        workspaceRoot="/Users/dev/project"
        onWorkspaceRootChange={onWorkspaceRootChange}
        workspaceFiles={['docs/my notes.md', 'docs/guide.md']}
      />
    );
  };
  render(<Wrapper />);

  fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Operator capability is required');

  const textarea = screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement;
  fireEvent.change(textarea, { target: { value: '@docs', selectionStart: 5 } });
  expect(await screen.findByRole('button', { name: /@docs\/guide\.md/ })).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: /my notes/ })).not.toBeInTheDocument();
});

test('queries workspace files on demand and refreshes suggestions when results arrive', () => {
  jest.useFakeTimers();
  const onWorkspaceFileQuery = jest.fn();
  try {
    const Wrapper: React.FC<{ files: string[] }> = ({ files }) => {
      const [draft, setDraft] = React.useState('');
      return (
        <EnhancedChatInput
          value={draft}
          onChange={setDraft}
          onSubmit={jest.fn()}
          enableVoice={false}
          workspaceRoot="/Users/dev/project"
          onWorkspaceRootChange={jest.fn()}
          workspaceFiles={files}
          onWorkspaceFileQuery={onWorkspaceFileQuery}
        />
      );
    };
    const { rerender } = render(<Wrapper files={['README.md']} />);
    const textarea = screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement;
    fireEvent.change(textarea, { target: { value: '@deep', selectionStart: 5 } });
    jest.advanceTimersByTime(160);
    expect(onWorkspaceFileQuery).toHaveBeenCalledWith('deep');

    rerender(<Wrapper files={['packages/core/deep_module.ts']} />);
    expect(screen.getByRole('button', { name: /@packages\/core\/deep_module\.ts/ })).toBeInTheDocument();
  } finally {
    jest.useRealTimers();
  }
});
