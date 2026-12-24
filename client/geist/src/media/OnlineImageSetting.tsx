import React from 'react';

export function OnlineImageSetting({
  current,
  change,
  disabled,
}: {
  current?: string | null;
  change: (value: string | null) => void;
  disabled?: boolean;
}) {
  return (
    <label className="online-image-setting">
      <input
        type="checkbox"
        disabled={disabled}
        checked={current === 'online'}
        onChange={(e) => change(e.target.checked ? 'online' : null)}
      />
      <span>
        Use the online image API for chat tools
        <small>
          Enabling this replaces the local image default and sends image prompts to the provider.
        </small>
      </span>
    </label>
  );
}
