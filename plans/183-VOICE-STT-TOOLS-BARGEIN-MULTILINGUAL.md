# 183 — Local Voice Gaps: Managed STT, Voice Tools, Barge-In, Multilingual & Concurrency Caps

Stacked on `codex/local-voice-models` (PR #355). Consolidates local STT/VAD improvements (superseding PR #298) and concurrency slot caps (superseding PR #419), and closes four remaining gaps in Geist's voice stack.

## Existing Implementation (on `codex/local-voice-models`)
- `app/services/local_models.py`: Curated managed local LLM and TTS (`modality="tts"`) artifacts with pinned revisions, completion manifests, disk space checks, download/cancel/remove API, and `runtime_ready` reporting.
- `app/services/voice_catalog.py`: TTS provider catalog (`SUPPORTED_TTS_PROVIDERS`) enriched with managed artifact status.
- `app/services/voice_session.py` & `app/api/v1/endpoints/voice.py`: Half-duplex `/api/v1/voice/stream` WebSocket and `/api/v1/voice/upload` HTTP endpoint using RMS VAD, hardcoded `language="en"`, MMS or OpenAI Whisper STT, and direct `agent.stream_complete_text()` (bypassing `ChatOrchestrator`).
- `client/geist/src/Models.tsx`, `VoiceSettings.tsx`, `useVoiceModels.tsx`, `useVoiceSelection.ts`, `useVoiceChat.tsx`, `pipelineVoiceSession.ts`, `localVoiceSession.ts`: Voice model downloads (`modality === 'tts'`), TTS selector, and half-duplex WebAudio playback.

## Additions & Changes

### Gap #1 — Managed Local STT, STT Catalog, Shared Cache & Silero VAD Fix
- `app/services/local_models.py`: Add curated `whisper-large-v3-turbo-transformers` artifact (`modality="stt"`, `backend="transformers_whisper"`, `runtime="transformers_whisper"`, `repo_id="openai/whisper-large-v3-turbo"`, pinned revision, `validation_profile="whisper_stt_transformers"`). Kept out of the chat LLM catalog (`modality="stt"`).
- `adapters/shared_model_cache.py`: Process-wide thread-safe cache (`get_shared_model`, `clear_shared_models`).
- `adapters/local_whisper_adapter.py`: `TransformersWhisperAdapter` loading strictly from the managed local artifact directory (`local_files_only=True`) via `AutoModelForSpeechSeq2Seq` + `AutoProcessor`, using `shared_model_cache`.
- `adapters/faster_whisper_adapter.py` & `adapters/parakeet_adapter.py`: Optional local STT adapters guarded by lazy imports / `importlib.util.find_spec`.
- `app/services/stt.py`: `STTAdapter` protocol, `SUPPORTED_STT_PROVIDERS`, allowlisted model validation, `get_supported_stt_providers()` with managed artifact + `runtime_ready` status, `default_stt_provider()` (preferring installed & runtime-ready local Whisper over `mms`), and `create_stt_adapter()`.
- `app/services/vad.py`: `VADProvider`, `RMSVAD`, `SileroVAD`, `create_vad("auto")`. Fix the 512-sample chunking remainder bug in `SileroVAD.is_speech()` by carrying `self._remainder` across chunks and clearing it in `reset()`.
- `app/api/v1/endpoints/voice.py`: Include `stt_providers` and `default_stt_provider` in `GET /api/v1/voice/models`; accept `stt_model` in `/stream` and `/upload`.
- Frontend (`Models.tsx`, `VoiceSettings.tsx`, `useVoiceModels.tsx`, `useVoiceSelection.ts`, `useVoiceChat.tsx`, `pipelineVoiceSession.ts`): Surface `modality === 'stt'` under Voice models in `Models.tsx`, expose STT provider + model selector in `VoiceSettings.tsx` with readiness gating, and pass `stt_provider` & `stt_model` to `/api/v1/voice/stream`.

### Gap #2 — Tool Calling & Mandatory On-Screen Approval Gates
- `app/services/voice_session.py` & `app/api/v1/endpoints/voice.py`:
  - Add `enable_tools: bool = True` to `/api/v1/voice/stream` and `VoiceSessionService`.
  - When an orchestrator (`ChatOrchestrator`) is provided and `enable_tools=True`, route spoken turns through `orchestrator.stream(...)` with a cooperative `threading.Event` cancellation token.
  - Forward structured tool lifecycle events (`run_started`, `tool_call`, `tool_approval_required`, `tool_result`, `cancelled`) over `/api/v1/voice/stream` while feeding **only** natural-language assistant prose (`text_delta` / final assistant text, never raw tool JSON/outputs) into `_ready_tts_segments` -> TTS.
  - Security invariant: verbal speech never approves tools; approvals require explicit UI submission to `/agent/runs/{run_id}/tool_approval`. Stop, reset, barge-in, or disconnect immediately sets the cancellation event and cancels the active run & pending approvals.
- Live Voice (`app/models/live_voice.py`, `app/services/live_voice.py`, `client/geist/src/Hooks/useLiveTools.ts`, `client/geist/src/Utils/liveVoiceSession.ts`, `client/geist/src/Utils/localVoiceSession.ts`, `client/geist/src/Hooks/useVoiceChat.tsx`, `client/geist/src/Components/EnhancedChatInput.tsx`, `client/geist/src/Components/LiveCallPanel.tsx`):
  - Bring over memory-disabled call-scoped tool delegation (`useLiveTools.ts`), on-screen tool approval cards in `LiveCallPanel.tsx`, and hangup cancellation for both OpenAI Live and Local Live (Moshi) sessions.

### Gap #3 — Safe Client Barge-In With Half-Duplex Fallback
- `VoiceSettings.tsx` & `useVoiceSelection.ts`: Persisted `bargeInEnabled` toggle (default `false`, keeping strict half-duplex echo gating unless enabled).
- `pipelineVoiceSession.ts`: Request `{ echoCancellation: true, noiseSuppression: true, autoGainControl: true }`. When `bargeInEnabled` is true and assistant playback/processing is active, run a stricter sustained-speech detector (elevated RMS threshold + consecutive frame count ~250ms) with a small onset pre-roll buffer. On trigger: immediately stop WebAudio playback, send `{"type": "barge_in"}`, flush the buffered onset PCM frames, and continue streaming mic audio.
- `app/api/v1/endpoints/voice.py`: Handle `{"type": "barge_in"}` by cancelling any in-flight turn/orchestrator run, resetting `voice_service`, sending `{"type": "barge_in_ack"}`, and immediately accepting the subsequent binary PCM frames.

### Gap #4 — Multilingual STT Language Routing
- Replace hardcoded `language="en"` across `VoiceSessionService`, `voice.py` (`/stream`, `/upload`), `dictation.py`, and STT adapters with `stt_language: str = "auto"`.
- Normalize ISO-639-1 (`en`, `es`, `fr`, `de`, `ja`, `zh`, etc.) <-> ISO-639-3 (`eng`, `spa`, `fra`, `deu`, `jpn`, `cmn`, etc.) in `MMSAdapter` (resolving `"auto"` via optional fallback language or `"eng"`).
- Pass `None` (automatic language detection) to Whisper adapters (`WhisperAdapter`, `TransformersWhisperAdapter`, `FasterWhisperAdapter`) when `stt_language == "auto"`, and normalized ISO-639-1 otherwise.
- Expose `sttLanguage` selector in `VoiceSettings.tsx` / `useVoiceSelection.ts` and forward `stt_language` to `/api/v1/voice/stream`.

### Consolidated TTS Providers & Optional Dependencies (from PR #298 / Plan 155)
- `app/services/voice_catalog.py` & `app/services/tts.py`:
  - Added cross-platform `KokoroPyTorchTTSProvider` under provider id `kokoro_pytorch` (`hexgrad/Kokoro-82M` via the optional `kokoro` pip package), backed by `adapters/shared_model_cache.py` with per-segment locking and strict allowlist validation on `voice`, `language`, and `speed` (rejecting `.pt` filesystem paths and comma-blended voices). The bare `kokoro` provider id remains reserved for #355's managed MLX artifact (`KokoroMLXTTSProvider`).
  - Added experimental `CosyVoice2TTSProvider` (`cosyvoice2`, `FunAudioLLM/CosyVoice2-0.5B`) with native `stream=True` incremental synthesis, backed by `adapters/shared_model_cache.py`. Its zero-shot reference voice is read exclusively from server environment variables (`COSYVOICE2_PROMPT_AUDIO` / `COSYVOICE2_PROMPT_TEXT`), never client input.
- `scripts/download_models.py`: Added `kokoro-82m` and `cosyvoice2-0.5b` entries to `VOICE_MODELS`.
- Prepared `voice-sota` optional dependency block (not yet declared in `pyproject.toml`/`uv.lock` to preserve this PR's zero-lockfile-change contract and because regenerating `uv.lock` requires a Python 3.11 + `uv` toolchain):

```toml
voice-sota = [
    "faster-whisper==1.2.1",
    "silero-vad==6.2.3",
    "kokoro==0.9.4",
    # misaki would otherwise pip-install its spaCy model at first use.
    "en-core-web-sm==3.8.0",
]
```

This extra reuses the existing `en-core-web-sm` wheel URL under `[tool.uv.sources]` introduced by PR #355 (`https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl`).

### Concurrency & Starvation Caps (from PR #419)
- `app/api/v1/endpoints/voice.py`: `_acquire_voice_stream_slot` / `_release_voice_stream_slot` (`GEIST_MAX_VOICE_STREAM_SESSIONS=2`, close `1013` on `/stream`, `503` on `/upload`).
- `app/services/local_live_voice.py`: `_acquire_relay_slot` / `_release_relay_slot` (`GEIST_MAX_LOCAL_LIVE_VOICE_SESSIONS=1`, close `1013`).
- `app/services/chat_orchestrator.py`: `RunCapacityError` (`GEIST_MAX_CONCURRENT_CHAT_RUNS=8`, yields `error` with `code="run_capacity_reached"`).
