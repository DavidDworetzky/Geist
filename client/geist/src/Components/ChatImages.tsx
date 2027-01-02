import React, { useRef, useState } from 'react';
import useChatImages, { savedImageUrl } from '../Hooks/useChatImages';
import './ChatImages.css';

type Draft = ReturnType<typeof useChatImages>;

function Preview({ src, alt }: { src: string; alt: string }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [open, setOpen] = useState(false);
  const close = () => {
    dialog.current?.close();
    setOpen(false);
  };
  return <>
    <button className="chat-image-preview" type="button" aria-label={`Enlarge ${alt.toLowerCase()}`}
      onClick={() => { setOpen(true); dialog.current?.showModal(); }}>
      <img src={src} alt={alt} loading="lazy" />
    </button>
    <dialog ref={dialog} className="chat-image-viewer" aria-label="Screenshot preview"
      onCancel={event => { event.preventDefault(); close(); }}>
      <button type="button" onClick={close}>Close preview</button>
      {open && <img src={src} alt={`Full size ${alt.toLowerCase()}`} />}
    </dialog>
  </>;
}

export function ScreenshotPicker({ draft, disabled }: { draft: Draft; disabled: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  return <>
    <input
      hidden ref={input} type="file" multiple accept="image/png,image/jpeg"
      onChange={event => {
        void draft.attach(Array.from(event.target.files ?? []));
        event.target.value = '';
      }}
    />
    <button type="button" disabled={disabled || draft.busy}
      title="Paste, drop or choose PNG or JPEG screenshots"
      onClick={() => input.current?.click()}>
      Attach screenshot
    </button>
  </>;
}

export function ScreenshotDraft({ draft, blocked }: { draft: Draft; blocked: boolean }) {
  const { attachments, consent, temporary, error, busy } = draft;
  if (!attachments.length && !error && !busy) return null;

  return (
    <div className="chat-image-draft">
      <div className="chat-screenshots">
        {attachments.map((image, index) => (
          <div className="chat-screenshot" key={index}>
            <Preview src={'id' in image ? image.src : image.data}
              alt={`Screenshot ${index + 1}`} />
            <button type="button" aria-label={`Remove screenshot ${index + 1}`}
              disabled={busy} onClick={() => draft.remove(index)}>×</button>
          </div>
        ))}
        {consent ? (
          <div className="chat-image-consent" role="alertdialog" aria-label="Share screenshots"
            onKeyDown={event => { if (event.key === 'Escape') draft.cancel(); }}>
            <p>Send these screenshots to {consent.provider} ({consent.destination}) for {consent.model}?</p>
            <button className="button button-secondary" type="button" autoFocus onClick={draft.cancel}>
              Keep editing
            </button>
            <button className="button" type="button" onClick={consent.approve}>Send screenshots</button>
          </div>
        ) : (
          <span role="status">
            {busy ? 'Preparing screenshots…'
              : blocked && attachments.length ? 'Remove screenshots to use side chat or add instructions.'
              : attachments.length ? (temporary
                ? 'Incognito · Included in follow-ups until removed or you leave this chat. Saved text may still describe the image.'
                : 'Saved with this chat when sent. Requires a vision model.')
              : null}
          </span>
        )}
      </div>
      {error && <div role="alert">{error} <button type="button" className="button button-small"
        onClick={draft.cancel}>Dismiss</button></div>}
    </div>
  );
}

export function SavedScreenshots({ chatId, ids, reuse }: {
  chatId: number;
  ids: string[];
  reuse?: (id: string) => void;
}) {
  return (
    <div className="chat-screenshots">
      {ids.map((id, index) => (
        <div className="chat-screenshot" key={id}>
          <Preview src={savedImageUrl(chatId, id)} alt={`Saved screenshot ${index + 1}`} />
          {reuse && <button type="button" aria-label={`Reuse screenshot ${index + 1}`}
            onClick={() => reuse(id)}>Reuse</button>}
        </div>
      ))}
    </div>
  );
}
