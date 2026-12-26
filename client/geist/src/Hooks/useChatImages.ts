import { useCallback, useLayoutEffect, useRef, useState } from 'react';
import { profileUrl } from '../agentProfiles';
import { ChatImageRequest } from '../chatTypes';
import { getAgentTypeFromSettings } from './useCompleteText';
import { UserSettings } from './useUserSettings';

const MIB = 1024 * 1024;
type NewImage = { data: string; size: number };
type Attachment = NewImage | { id: string; src: string };
type Send = (request: ChatImageRequest, signal: AbortSignal) => Promise<boolean>;
type Consent = { provider: string; destination: string; model: string; approve: () => void };

function readImage(file: File): Promise<NewImage> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    const fail = () => reject(new Error('Could not read the screenshot. Choose a valid PNG or JPEG.'));
    reader.onerror = fail;
    reader.onload = () => {
      const data = String(reader.result);
      const preview = new Image();
      preview.onerror = fail;
      preview.onload = () => {
        if (preview.naturalWidth * preview.naturalHeight > 16000000) {
          reject(new Error('Crop or resize screenshots to 16 megapixels or less.'));
        } else {
          resolve({ data, size: file.size });
        }
      };
      preview.src = data;
    };
    reader.readAsDataURL(file);
  });
}

export function savedImageUrl(chatId: number, id: string) {
  return profileUrl(`/agent/chat_sessions/${chatId}/images/${encodeURIComponent(id)}`);
}

export default function useChatImages(
  routeId: number | null,
  assignedId: number | null,
  temporary: boolean,
  settings: UserSettings | null,
) {
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [consent, setConsent] = useState<Consent>();
  const operation = useRef<AbortController>();
  const scope = useRef({ routeId, temporary });
  const chatId = routeId ?? assignedId;

  const cancel = useCallback(() => {
    operation.current?.abort();
    operation.current = undefined;
    setConsent(undefined);
    setBusy(false);
    setError('');
  }, []);

  const clear = useCallback(() => {
    cancel();
    setAttachments([]);
  }, [cancel]);

  // A successful first turn changes the URL from /chat to /chat/:id.
  // Every other navigation or privacy boundary discards the image draft.
  useLayoutEffect(() => {
    const previous = scope.current;
    scope.current = { routeId, temporary };
    if (previous.temporary !== temporary || (previous.routeId !== routeId
      && !(previous.routeId === null && routeId === assignedId))) clear();
  }, [routeId, assignedId, temporary, clear]);

  useLayoutEffect(() => () => operation.current?.abort(), []);

  // A pending approval is specific to the selected provider and model.
  useLayoutEffect(cancel, [cancel, settings?.default_agent_type, settings?.default_local_model,
    settings?.default_online_model, settings?.default_online_provider, settings?.privacy_mode]);

  const begin = () => {
    const controller = new AbortController();
    operation.current = controller;
    setBusy(true);
    setError('');
    return controller.signal;
  };

  const finish = (signal: AbortSignal) => {
    if (signal.aborted) return;
    operation.current = undefined;
    setBusy(false);
  };

  const attach = async (files: File[]) => {
    if (!files.length || operation.current) return;
    if (attachments.length + files.length > 4) return setError('Attach up to four screenshots per message.');
    if (files.some(file => !['image/png', 'image/jpeg'].includes(file.type))) {
      return setError('Choose PNG or JPEG screenshots.');
    }
    const size = attachments.reduce((total, image) => total + ('size' in image ? image.size : 0), 0);
    if (files.some(file => file.size > 8 * MIB)
      || files.reduce((total, file) => total + file.size, size) > 16 * MIB) {
      return setError('Screenshots must be at most 8 MiB each and 16 MiB combined.');
    }
    const signal = begin();
    try {
      const images = await Promise.all(files.map(readImage));
      if (!signal.aborted) setAttachments([...attachments, ...images]);
    } catch (reason) {
      if (!signal.aborted) setError((reason as Error).message);
    } finally {
      finish(signal);
    }
  };

  const reuse = useCallback((id: string) => {
    if (chatId === null || operation.current || attachments.some(image => 'id' in image && image.id === id)) return;
    if (attachments.length >= 4) return setError('Attach up to four screenshots per message.');
    setError('');
    setAttachments([...attachments, { id, src: savedImageUrl(chatId, id) }]);
  }, [attachments, chatId]);

  const remove = (index: number) => {
    if (operation.current) return;
    setAttachments(attachments.filter((_, i) => i !== index));
    setError('');
  };

  const submit = async (send: Send) => {
    if (operation.current || !attachments.length) return;
    const signal = begin();
    const imageIds = attachments.flatMap(image => 'id' in image ? [image.id] : []);
    const images = attachments.flatMap(image => 'data' in image ? [image.data] : []);
    try {
      const response = await fetch('/agent/vision/preflight', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal,
        body: JSON.stringify({
          agent_type: getAgentTypeFromSettings(settings),
          chat_id: chatId,
          image_ids: imageIds,
          temporary_images: temporary,
        }),
      });
      const result = await response.json();
      if (signal.aborted) return;
      if (!response.ok || typeof result?.consent_required !== 'boolean'
        || (result.consent_required && (!result.provider || !result.destination || !result.image_consent))) {
        setError(typeof result?.detail === 'string' ? result.detail : 'Select a vision-capable chat model or remove the screenshots.');
        finish(signal);
        return;
      }

      const approve = async () => {
        if (signal.aborted) return;
        setConsent(undefined);
        try {
          const completed = await send({
            images,
            image_ids: imageIds,
            temporary_images: temporary,
            image_consent: result.image_consent,
          }, signal);
          if (!signal.aborted && completed && !temporary) setAttachments([]);
        } finally {
          finish(signal);
        }
      };
      if (result.consent_required) {
        setConsent({ provider: result.provider, model: result.model, destination: result.destination, approve });
      } else {
        await approve();
      }
    } catch {
      if (!signal.aborted) setError('Could not verify vision support. Try again or remove the screenshots.');
      finish(signal);
    }
  };

  return { attachments, temporary, busy, error, consent, cancel, clear, attach, reuse, remove, submit };
}
