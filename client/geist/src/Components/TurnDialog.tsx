import { ReactNode, useEffect, useId, useRef } from 'react';
import { createPortal } from 'react-dom';
import { acknowledgeModalBackdrop } from '../Utils/modalFeedback';
import './TurnDialog.css';

interface Props {
  title: string;
  children: ReactNode;
  onClose: () => void;
  wide?: boolean;
  busy?: boolean;
}

export default function TurnDialog({ title, children, onClose, wide, busy }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => {
    const element = dialog.current;
    const previous = document.activeElement as HTMLElement | null;
    element?.showModal();
    return () => {
      element?.close();
      if (previous?.isConnected) previous.focus();
    };
  }, []);
  return createPortal(
    <dialog ref={dialog} aria-labelledby={id} aria-busy={busy}
      className={'turn-dialog' + (wide ? ' turn-dialog-wide' : '')}
      onPointerDown={acknowledgeModalBackdrop}
      onCancel={event => { event.preventDefault(); if (!busy) onClose(); }}>
      <header>
        <h2 id={id}>{title}</h2>
        <button type="button" aria-label={'Close ' + title} onClick={onClose} disabled={busy}>×</button>
      </header>
      {children}
    </dialog>,
    document.body,
  );
}
