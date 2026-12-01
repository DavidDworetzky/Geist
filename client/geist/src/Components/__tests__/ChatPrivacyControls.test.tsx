import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import ChatPrivacyControls from '../ChatPrivacyControls';

describe('ChatPrivacyControls', () => {
  test('switches privacy mode directly from chat toolbar menu', () => {
    const onPrivacyModeChange = jest.fn();
    const onEnableIncognito = jest.fn();

    render(
      <ChatPrivacyControls
        privacyMode="standard"
        memoryEnabled
        onPrivacyModeChange={onPrivacyModeChange}
        onEnableIncognito={onEnableIncognito}
      />,
    );

    const trigger = screen.getByRole('button', { name: 'Privacy mode: Standard' });
    fireEvent.click(trigger);

    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Local-Only' }));
    expect(onPrivacyModeChange).toHaveBeenCalledWith('local_only');
  });

  test('triggers one-click Incognito (Local-Only + Memory Off) and reflects active label', () => {
    const onPrivacyModeChange = jest.fn();
    const onEnableIncognito = jest.fn();

    const { rerender } = render(
      <ChatPrivacyControls
        privacyMode="standard"
        memoryEnabled
        onPrivacyModeChange={onPrivacyModeChange}
        onEnableIncognito={onEnableIncognito}
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Privacy mode: Standard' }));
    fireEvent.click(screen.getByRole('menuitem', { name: 'Incognito (Local-Only + Memory Off)' }));
    expect(onEnableIncognito).toHaveBeenCalledTimes(1);

    rerender(
      <ChatPrivacyControls
        privacyMode="local_only"
        memoryEnabled={false}
        onPrivacyModeChange={onPrivacyModeChange}
        onEnableIncognito={onEnableIncognito}
      />,
    );

    expect(screen.getByRole('button', { name: 'Privacy mode: Incognito' })).toBeInTheDocument();
  });
});
