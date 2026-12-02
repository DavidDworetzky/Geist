# Voice stack test coverage map

## Status

Test-planning document for the voice stack being merged into `main`. It changes no code. It maps
each voice feature area to the tests that exist today, the tests that should exist, manual
scenarios for Docker, native `MLX_BACKEND=1` on Apple Silicon, and the browser, and the edge cases
that must be exercised before release. It ends with a risk-ranked gap backlog and a release
sign-off checklist for David.

Grounded in the PR branches as of 2026-12-02. All three PRs were still open and are stacked, so
the combined tree was read from the top of the stack (`codex/voice-tool-calls`):

| PR | Branch | Head | Scope |
| --- | --- | --- | --- |
| [#355](https://github.com/DavidDworetzky/Geist/pull/355) | `codex/local-voice-models` | `310fbe3` | Managed voice model downloads (Kokoro MLX/Vera, Qwen3-TTS MLX, Magpie/NeMo), catalog/readiness, voice session hardening (WS responsiveness, cancel/stop, mic gating, VAD, Whisper PCM). Plan: `plans/164-CROSS-PLATFORM-VOICE-MODEL-DOWNLOADS.md`. |
| [#428](https://github.com/DavidDworetzky/Geist/pull/428) | `cursor/voice-gaps-stt-tools-bargein-lang` | `3ff6aea` | Stacked on #355. Managed STT (Transformers Whisper, faster-whisper, Parakeet, MMS), Silero VAD, shared model cache, pipeline tool approval gates, barge-in, multilingual routing, concurrency caps, `kokoro_pytorch` and CosyVoice2, threadpool offload, workspace/memory settings on voice turns, Whisper >30 s chunking, MMS language switching, orchestrator delta/dataclass events. Plan: `plans/183-VOICE-STT-TOOLS-BARGEIN-MULTILINGUAL.md`. |
| [#376](https://github.com/DavidDworetzky/Geist/pull/376) | `codex/voice-tool-calls` | `b00922a` | Merges #428. GPT-Live delegation to the existing tool catalog with on-screen approvals. Plan: `plans/158-LIVE-VOICE-TOOLS.md`. |

If the stack lands in a different order or is squashed, re-check the "Introduced by" column; the
file paths and test names stay valid.

## Priority scale

| Priority | Meaning |
| --- | --- |
| **P0** | Release blocker. Privacy leak, unapproved tool execution, a call that cannot be stopped, runtime network download in an offline/local-only posture, or a crash that takes down the backend. |
| **P1** | Must be verified (automated or manual) before sign-off. User-visible breakage of a primary path. |
| **P2** | Should be covered this cycle. Degraded behaviour with a workaround, or an optional provider. |
| **P3** | Nice to have. Experimental lanes, cosmetic, or already well covered indirectly. |

## Environments and commands

- **Docker (Linux, CPU):** `docker compose up -d`, UI at `http://localhost:3000`, backend at
  `127.0.0.1:5001`. Backend tests:
  `docker compose exec backend bash -lc 'cd /opt/geist && PYTHONPATH=/opt/geist pytest <paths> -q'`.
  MLX providers (Kokoro MLX, Qwen3 MLX) are unavailable here by design. `kokoro`, `faster-whisper`,
  `silero-vad` and CosyVoice are not in `uv.lock` (the `voice-sota` extra is only drafted in plan
  183), so those providers must report "runtime not ready" rather than fail mid-call.
- **Native Apple Silicon:** `make run MLX_BACKEND=1` for the backend plus `make services` for the
  Docker frontend on `:3000`. This is the only lane that exercises Kokoro MLX/Vera, Qwen3-TTS MLX,
  Moshi, and the `mlx-audio`/`misaki[en]`/`en-core-web-sm` lockfile pins.
- **Linux + NVIDIA (optional):** Magpie through the NeMo-Speech.cpp helper. Plan 164 still lists a
  real Magpie utterance as gated on runtime availability.
- **Frontend unit tests:** from `client/geist`,
  `CI=true npm test -- --watchAll=false --runInBand --runTestsByPath <paths>`, plus
  `./node_modules/.bin/tsc --noEmit`.
- **Browser:** Chrome and Safari (Safari matters for AudioContext sample-rate and echo
  cancellation differences). Use headphones for half-duplex checks and laptop speakers for
  echo/barge-in checks.

Paths below are relative to the repo root; frontend paths are relative to `client/geist/src/`.

---

## 1. Managed voice model downloads, catalog, and readiness

Code: `app/services/local_models.py`, `app/services/voice_catalog.py`,
`app/api/v1/endpoints/models.py` (`/api/v1/models/local/artifacts[/{id}/download|cancel]`),
`scripts/download_models.py` (`--voice_model`), `Models.tsx`, `Hooks/useLocalArtifacts.ts`,
`Hooks/useVoiceModels.tsx`. Artifacts: `kokoro-82m-bf16-mlx`, `qwen3-tts-0.6b-customvoice-mlx-6bit`,
`magpie-tts-multilingual-357m-nemo-speech`, `whisper-large-v3-turbo-transformers`.

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `tests/services/test_local_models.py` | One platform artifact per runtime, Kokoro snapshot requires only the curated Vera voice, Qwen TTS nested tokenizer, atomic bundle install and verification, bundle retry skips/hashes completed components once, NeMo runtime miss caching, checksum rejection, repair of invalid artifacts, restart reconciliation, resumable partial capacity accounting, out-of-space messages, single active download, cancellation while worker still running. | main + #355 |
| `tests/services/test_stt.py` | STT artifact excluded from LLM catalog, missing-file detection, pinned primary-weight revision, tampered primary weight rejected. | #428 |
| `tests/scripts/test_download_models.py` | Unknown voice model rejected, voice models land in the HF cache, registry covers every local TTS provider model. | #355 |
| `tests/agents/test_abliterated_catalog.py` | Voice artifacts do not leak into the chat model catalog. | #355 |
| `Models.test.tsx` | Voice downloads blocked while an LLM download runs, no duplicate cancel while cancelling, curated voice model download does not change the chat model. | #355 |
| `Components/__tests__/VoiceSettings.test.tsx` | Local voice disabled until weights and runtime are ready. | #355 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| P1 | Integration | API-level download → cancel → resume → verify for a **voice** artifact through `/api/v1/models/local/artifacts/{id}/download` with a fake HF server, asserting `GET /api/v1/voice/models` flips `runtime_ready` only after the completion manifest is written. Current coverage is service-level and mostly LLM/GGUF-shaped. |
| P1 | Unit | Removing an installed voice artifact while a voice session holds it (`require_installed` already returned a path) does not delete files out from under the provider, or fails the next turn with a contract error rather than a stack trace. |
| P1 | Unit | `default_stt_provider()` and the TTS default stay stable when an artifact is installed but its runtime is missing (e.g. Whisper weights present, `transformers` import fails). |
| P2 | Integration | `scripts/download_models.py --voice_model mms-1b-all` output is what `MMSAdapter` loads with `local_files_only=True` (a mismatch here means "downloaded but still offline-broken"). |
| P2 | Frontend | `Models.tsx` shows the STT (`modality === 'stt'`) artifact in the Voice section with progress, failed-retry, and remove states (only TTS paths are asserted today). |
| P3 | Unit | Platform filtering hides Magpie on macOS and MLX artifacts on Linux in the voice catalog response, not just the artifact list. |

### (c) Manual scenarios

1. **Native, fresh data dir — Vera download.** Start `make run MLX_BACKEND=1`, open Models →
   Voice models, download Kokoro 82M. Expected: progress bar, single Cancel action, verified
   install, Voice Settings enables "Vera" only after completion, chat model unchanged.
2. **Native — resume.** Start the Kokoro (or Whisper STT) download, kill the backend at ~40 %,
   restart. Expected: artifact shows a resumable partial, Retry reuses the partial (bytes do not
   restart from zero), checksum verified, no duplicate files under the Geist data directory.
3. **Native — tamper.** After install, overwrite one byte of the primary weight file, restart.
   Expected: status reconciles to not-installed/repair, voice option disabled with a reason, no
   synthesis attempted.
4. **Docker — platform filtering.** `docker compose up -d`, open Models. Expected: no MLX voice
   artifacts offered; Magpie shown only if the platform supports it and reported as runtime-not-
   ready without the NeMo runtime; `curl -fsS http://localhost:3000` returns 200 and backend logs
   have no errors.
5. **Concurrent download guard.** Start an LLM download, then try a voice download. Expected:
   voice download blocked with an explanation; no second worker starts.

### (d) Edge cases

Download resume after crash, checksum mismatch, out of disk mid-download, remove during active
session, cancel during bundle staging (Magpie composite), HF gated repo without token, artifact
present but runtime missing, catalog fetched before reconciliation finishes.

---

## 2. TTS providers

Code: `app/services/tts.py`, `app/services/local_tts_process.py`, `app/services/magpie_tts_worker.py`,
`adapters/shared_model_cache.py`. Providers: `kokoro` (MLX, Vera/`af_heart`), Qwen3-TTS MLX,
Magpie (isolated helper process), `kokoro_pytorch` (`hexgrad/Kokoro-82M`), `cosyvoice2`, OpenAI.

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `tests/services/test_tts.py` | Provider construction without loading models, Kokoro MLX streams PCM from the managed voice path only, rejects unmanaged voices, fails before Misaki can download missing assets, Qwen custom-voice streaming, Magpie rate announced before first PCM and abandoned stream closed, allowlist rejection for unlisted local/OpenAI/kokoro_pytorch/cosyvoice2 models, `kokoro_pytorch` voice/language/speed allowlists, `.pt` path rejection, shared pipeline across sessions, generator closed on early stop, CosyVoice2 native streaming, server-env-only zero-shot prompt, missing-package friendly errors. | main + #355 + #428 |
| `tests/services/test_local_tts_process.py` | Framed binary PCM, worker reuse, worker error surfacing, abandoned utterance restarts worker without stale audio, timeout invalidates exchange, recoverable error keeps worker warm, exit-handler cleanup, invalid requests rejected before native synthesis. | #355 |
| `tests/test_shared_model_cache.py` | Slow load does not block other keys; concurrent callers load a key once (per-model lock). | #428 |
| `tests/services/test_voice_session.py` | `test_missing_local_tts_runtime_returns_contract_error`, `test_close_releases_tts_provider`, sentence segmentation (`test_ready_tts_segments_retains_unfinished_tail`, `test_decimal_across_tokens_is_not_split`). | main + #355 |
| `Hooks/__tests__/useVoiceChat.test.tsx` | `audio_start` sample-rate metadata, non-overlapping scheduling across turns, late Blob after stop is dropped. | #355 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| **P0** | Unit | **No runtime downloads for `kokoro_pytorch`, CosyVoice2, faster-whisper, Parakeet.** `KPipeline(repo_id="hexgrad/Kokoro-82M")`, `snapshot_download(self.model)` in `CosyVoice2TTSProvider`, `WhisperModel(self.model_id)` and `ASRModel.from_pretrained(model_name=...)` all fetch from the network on a cold cache. Add tests with `HF_HUB_OFFLINE=1` and a network sentinel (as done for Misaki) asserting each provider fails closed with an actionable "model not installed" error, and that the catalog reports them not ready. Either gate them behind managed artifacts or document them as explicitly online-fetching optional lanes. |
| P1 | Unit | Shared model cache: a load that raises does not poison the key (next caller retries) and does not deadlock the per-model lock. |
| P1 | Unit | Magpie helper crash mid-utterance during a live session surfaces one `error` event, keeps the WebSocket open, and the next turn restarts the worker. |
| P2 | Integration | Kokoro MLX real synthesis in a clean process with HF offline (native-only, mark `@pytest.mark.mlx` / skip off Apple Silicon) to lock the plan 164 evidence (first utterance ~2.3 s cold, ~100 ms warm) into a regression check. |
| P2 | Unit | `kokoro_pytorch` and Kokoro MLX share no cache key (bare `kokoro` id reserved for MLX is tested; cache-key collision is not). |
| P3 | Unit | Qwen3-TTS MLX cancellation between chunks closes the generator (asserted generically, not for the Qwen provider). |

### (c) Manual scenarios

1. **Native — Vera offline.** Install Kokoro, then disable networking (Wi-Fi off) and restart
   `make run MLX_BACKEND=1`. Start a pipeline voice call with Vera, ask a two-sentence question.
   Expected: audio starts after the first complete sentence, no network/package-install attempt in
   logs, second sentence plays without a gap or overlap.
2. **Native — Qwen experimental lane.** Select Qwen3-TTS, repeat. Expected: same contract; if
   slower, still no overlap and Stop is immediate.
3. **Docker — kokoro_pytorch absent.** Select `kokoro_pytorch` if listed. Expected: disabled with
   "runtime not ready"; forcing it via query string returns a contract error event, not a 500.
4. **Browser — sample rates.** On Safari and Chrome, play Vera (24 kHz) and an OpenAI voice.
   Expected: correct pitch on both (sample rate taken from `audio_start`).

### (d) Edge cases

Missing model on a cold cache, misaki/spaCy missing, worker crash, abandoned stream after Stop,
decimal/abbreviation splitting, very long unpunctuated responses (180-char forced split), Unicode
and non-English text into an English-only voice.

---

## 3. STT providers, language routing, and long audio

Code: `app/services/stt.py`, `adapters/local_whisper_adapter.py` (`WHISPER_WINDOW_SAMPLES = 30 s`
chunking), `adapters/faster_whisper_adapter.py`, `adapters/parakeet_adapter.py`,
`adapters/mms_adapter.py`, `adapters/whisper_adapter.py` (OpenAI), `app/services/dictation.py`
(`MAX_DICTATION_BYTES` = 120 s PCM16), `/api/v1/voice/transcribe`, `stt_language` on `/stream` and
`/upload`.

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `tests/services/test_stt.py` | Transformers Whisper requires installed artifact, `local_files_only`, language routing, `test_local_whisper_transcribes_audio_past_thirty_seconds`, default prefers installed local Whisper, model allowlist and optional runtime guards, ISO-639-1/-3 normalization and MMS mapping. | #428 |
| `tests/services/test_voice_stt_adapters.py` | Whisper float→PCM WAV encoding, MMS lazy/shared/offline, switch back to English reloads adapter, English without cached adapter reloads base, failed adapter load keeps tokenizer on previous language, adapter load never retries without offline flag. | #355 + #428 |
| `tests/services/test_voice_gaps.py` | `test_voice_session_multilingual_stt_language_routing`. | #428 |
| `tests/services/test_dictation.py` | Invalid audio rejected before model load; Whisper receives WAV without an agent. | main |
| `tests/api/test_live_voice_api.py` | Dictation returns text only, rejects invalid provider and oversize recording. | main |
| `Components/__tests__/VoiceSettings.gaps.test.tsx` | Uninstalled local STT disabled, language change, keeps a supported language, falls back when a model lacks the language or auto-detect. | #428 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| P1 | Unit | Streaming session forces a phrase boundary at 30 s of buffered speech (`check_phrase_boundary`), so a 45 s monologue on `/stream` becomes two turns. Assert both turns are transcribed and the split does not drop the samples between them. Only the adapter-level >30 s chunking is tested. |
| P1 | Unit | OpenAI Whisper adapter with >30 s / large WAV from `/upload` (API size limit) returns a clear error instead of a provider stack trace. |
| P1 | Unit | MMS language switching under concurrency: two sessions with different `stt_language` on the shared `_MODEL` do not transcribe with each other's adapter (the adapter is process-global; per-model lock behaviour should be asserted). |
| P2 | Unit | faster-whisper and Parakeet language routing (`None` for `auto`) and missing-runtime guards (only Transformers Whisper and MMS have routing tests). |
| P2 | Integration | `/api/v1/voice/transcribe` with `stt_language=es` and `stt_model` override end-to-end through the FastAPI client. |
| P3 | Frontend | `stt_language` and `stt_model` are present on the `/api/v1/voice/stream` URL built by `pipelineVoiceSession.ts`. |

### (c) Manual scenarios

1. **Native — language switch.** Voice Settings → STT Local Whisper, language Auto. Speak English,
   then Spanish, then set language to French and speak French. Expected: correct transcripts;
   switching back to English works without restarting.
2. **Docker — MMS switching.** STT MMS, language Spanish, speak; switch to English. Expected: first
   switch loads the Spanish adapter offline (pre-fetched via `--voice_model mms-1b-all`); no HF
   network request in logs; switch back to English is correct.
3. **Long dictation.** Dictate ~60 s continuous speech. Expected: full transcript (no truncation at
   30 s), appended to draft, not auto-sent.
4. **Long streaming turn.** In a pipeline call, speak ~45 s without pausing. Expected: assistant
   responds after the forced 30 s boundary or after you finish; no lost words at the seam; Stop
   still works.

### (d) Edge cases

`auto` with MMS (falls back to TTS language or `eng`), region codes (`es-MX`, `en_US`), unsupported
language for the selected model, silence-only audio, odd-length PCM (rejected), >120 s dictation
(rejected), offline MMS adapter not cached.

---

## 4. VAD and microphone gating

Code: `app/services/vad.py` (`RMSVAD`, `SileroVAD` with 512-sample remainder carry, `create_vad("auto")`),
`VoiceSessionService.add_audio_chunk` pre-roll, `Utils/pipelineVoiceSession.ts` half-duplex gating,
`Hooks/voicePcm.ts`.

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `tests/services/test_vad.py` | RMS threshold, Silero 64-sample remainder across 1600-sample chunks, Silero runtime error degrades to RMS, `auto` falls back when Silero missing. | #428 |
| `tests/services/test_voice_session.py` | Empty frames ignored and pre-roll preserves soft onset, VAD uses sample duration, phrase boundary detection. | main + #355 |
| `Utils/__tests__/pipelineVoiceSession.test.ts` | Strict half-duplex gating when barge-in disabled. | #428 |
| `Hooks/__tests__/voicePcm.test.ts` | PCM clipping, unsupported capture rate rejected. | #355 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| P2 | Unit | `reset()` clears the Silero remainder and LSTM state so a barge-in turn does not inherit the previous utterance's tail. |
| P2 | Frontend | Mic frames are not sent while assistant playback is active and barge-in is off, including during the gap between scheduled TTS chunks (echo leak). |
| P3 | Unit | RMS threshold behaviour at 8 kHz/48 kHz capture after resampling. |

### (c) Manual scenarios

1. **Laptop speakers, barge-in off.** Pipeline call, ask a long question. Expected: assistant audio
   does not re-trigger transcription of itself; no self-conversation loop.
2. **Soft onset.** Begin a sentence quietly ("um, so…"). Expected: first word present in the
   transcript (pre-roll).

### (d) Edge cases

Background noise near threshold, Silero missing (Docker default), echo during inter-chunk gaps,
Bluetooth headset sample-rate switch mid-call.

---

## 5. Pipeline voice WebSocket session lifecycle (`/api/v1/voice/stream`)

Code: `app/api/v1/endpoints/voice.py` (`voice_stream`, `cancel_turn`, control messages `barge_in`,
`reset`, `stop`/`close`/`end`; events `ready`, `processing`, `transcript_partial`,
`transcript_final`, `done`, `error`, `stopped`, `reset_complete`, `barge_in_ack`),
`app/services/voice_session.py` (single-worker `ThreadPoolExecutor`, `threading.Event` cancellation,
cancellation-aware iterators), `Utils/pipelineVoiceSession.ts`, `Hooks/useVoiceChat.tsx`,
`Components/VoiceButton.tsx`, `Components/EnhancedChatInput.tsx`.

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `tests/services/test_voice_websocket.py` | Control acknowledged during blocking inference, disconnect during slow TTS closes generator and releases slot, barge-in during slow LLM stops first turn and runs second. | #355 + #428 |
| `tests/services/test_voice_session.py` | Event loop stays responsive during cancellation, streaming LLM cancellation closes generator, non-streaming cancellation before TTS, multi-chunk TTS cancellation between chunks, single worker thread for stream and TTS, close before response finalizer, reset, error handling, full audio→transcript flow. | main + #355 |
| `tests/services/test_voice_gaps.py` | `add_audio_chunk` offloaded off the event loop; agent context built on the same worker thread. | #428 |
| `Hooks/__tests__/useVoiceChat.test.tsx` | Recording cleaned up on unexpected socket close, recoverable server error keeps mic session, Stop stops every scheduled source. | #355 |
| `Components/__tests__/VoiceButton.test.tsx`, `Components/__tests__/EnhancedChatInput.voice.test.tsx`, `Components/__tests__/EnhancedChatInput.test.tsx` | Stop/End usable while processing or when the composer disables voice; controls visible with a reason while chat settings load or fail. | #355 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| **P0** | Integration | Disconnect mid-LLM with the **real** `ChatOrchestrator` (not a fake agent): the run is cancelled in `RunControlRegistry`, the voice slot is released, no assistant message is persisted as complete, and the backend logs no unhandled exception. The current disconnect test uses slow TTS with a fake service. |
| P1 | Integration | `reset` followed immediately by new audio: `reset_complete` precedes the next `processing`, and no `text_chunk`/audio from the cancelled turn is delivered after `reset_complete`. |
| P1 | Integration | `stop` while a tool approval is pending: `stopped` is sent, the approval is denied/cancelled server-side, socket closes cleanly. |
| P1 | Frontend | `pipelineVoiceSession.ts` treats close code 1013 as "voice is busy, try again" rather than a generic end (`socket.onclose = () => this.dispose()` drops the code). |
| P2 | Integration | Malformed control JSON and unknown `type` produce a non-fatal `error` event and keep the session alive. |
| P2 | Unit | Backend exception in STT on one turn emits `error` + `done` and the next turn works (asserted at service level only). |

### (c) Manual scenarios

1. **Docker — basic call.** `docker compose up -d`; in a chat open Voice Settings → Live chat →
   pipeline voice; Start call, ask "What is 12 times 7?". Expected: `ready`, partial and final
   transcript, spoken answer, assistant message visible in the chat history.
2. **Stop mid-answer.** Ask for a long story; press End voice call mid-TTS. Expected: audio stops
   within ~200 ms, mic indicator off, no further audio arrives, Start is available again.
3. **Reset.** During an answer send reset (if exposed) or end and restart. Expected: clean state,
   next question answered normally.
4. **Disconnect.** Mid-answer close the tab. Expected: backend logs show the turn cancelled and the
   slot released; a new tab can immediately start a call (no 1013).
5. **Native — responsiveness.** With Vera on `make run MLX_BACKEND=1`, press Stop while the LLM is
   still producing its first token. Expected: `stopped` arrives promptly (event loop not blocked by
   MLX inference).

### (d) Edge cases

Client disconnect during model load, during LLM, during TTS, during approval wait; stop vs. reset
vs. barge-in racing with turn completion; double Stop; late Blob after Stop; WebSocket proxy idle
timeout on a long approval wait.

---

## 6. Barge-in

Code: `Utils/pipelineVoiceSession.ts` (sustained-speech detector ~250 ms, onset pre-roll flush,
`{"type": "barge_in"}`), `voice.py` (`barge_in` → `cancel_turn` → `barge_in_ack`),
`VoiceSettings.tsx`/`useVoiceSelection.ts` (`bargeInEnabled`, default `false`).

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `Utils/__tests__/pipelineVoiceSession.test.ts` | Barge-in after sustained speech stops playback, sends `barge_in`, flushes pre-roll; strict gating when disabled. | #428 |
| `tests/services/test_voice_gaps.py` | `test_websocket_barge_in_cancels_inflight_turn_and_accepts_new_audio`. | #428 |
| `tests/services/test_voice_websocket.py` | `test_barge_in_during_slow_llm_stops_first_turn_and_runs_second_turn`. | #428 |
| `Components/__tests__/VoiceSettings.gaps.test.tsx` | Toggle persisted and preserved across model changes. | #428 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| **P0** | Integration | Barge-in mid-LLM with the real orchestrator: the second turn must not fail with `RunAlreadyActiveError` ("This chat already has an active run") because the first run had not yet left `RunControlRegistry`. Assert ordering: registry entry removed before the next `processing`. |
| P1 | Integration | Barge-in mid-TTS (LLM finished, audio still synthesizing): TTS generator closed, no stale PCM after `barge_in_ack`, partial assistant text persisted as interrupted (or not at all) consistently with typed-chat cancellation. |
| P1 | Integration | Barge-in while a tool approval card is shown: pending approval cancelled, card cleared in the UI, the spoken interruption never counts as approval. `test_pipeline_voice_approval_gate_cancels_on_interrupt` covers the service; add the WebSocket + `useVoiceChat` path. |
| P2 | Frontend | Barge-in detector does not fire on assistant echo at typical laptop speaker volume (threshold regression fixture). |

### (c) Manual scenarios

1. **Barge-in mid-LLM.** Enable barge-in, use laptop speakers. Ask for a long list; as soon as
   "processing" shows (before audio), say "Stop, instead tell me the time." Expected: first turn
   abandoned, second transcript contains your full interruption including its first word, answer
   is about the new request.
2. **Barge-in mid-TTS.** Same, but interrupt while audio is playing. Expected: playback stops
   within ~250 ms of sustained speech, no tail audio from the first answer.
3. **Barge-in off.** Repeat with the toggle off. Expected: speaking during playback is ignored
   until the assistant finishes.
4. **Native.** Repeat 1–2 with Vera on `MLX_BACKEND=1` to catch MLX generator cancellation issues.

### (d) Edge cases

Barge-in racing `done`, repeated barge-in within one second, barge-in during approval, barge-in
with echo cancellation unavailable (Safari), barge-in during first-turn model load.

---

## 7. Pipeline voice tool orchestration and approval gates

Code: `VoiceSessionService._process_with_orchestrator` (`delta`/`text_delta` into TTS only,
`tool_call`, `tool_approval_required`, `tool_result`, `_event_payload` dataclass handling),
`voice.py` (`enable_tools`, `_get_voice_orchestrator`), approval submission to
`/agent/runs/{run_id}/tool_approval` via `submitVoiceToolApproval` in `Hooks/useLiveTools.ts`,
`Components/LiveCallPanel.tsx`, `app/services/tool_approvals.py` (`DEFAULT_APPROVAL_TIMEOUT_SECONDS
= 300`), `app/services/chat_orchestrator.py` (`approval_timeout`, `approval_stale`).

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `tests/services/test_voice_gaps.py` | Raw tool payloads excluded from TTS; approval gate cancels on interrupt. | #428 |
| `tests/services/test_voice_turn_settings.py` | Tool-enabled session requires workspace; `test_real_orchestrator_tool_call_surfaces_voice_approval_gate`. | #428 |
| `tests/services/test_tool_approvals.py` | Timeout denies, cancellation denies, cancel run denies only its calls, expired approval cannot win a late resolve, session grants expire, invocation-only approval. | main |
| `tests/services/test_approval_stream_lifecycle.py` | Approval keepalive releases worker; disconnect cancels. | main |
| `Components/__tests__/LiveCallPanel.test.tsx` | Arguments shown expanded before approval, markup rendered inert, long arguments truncated behind expand, collapse after decision, approval failures surfaced, buttons disabled in flight. | #428 |
| `Hooks/__tests__/useLiveTools.test.tsx` | Explicit decisions posted to `/agent/runs/{runId}/tool_approval`. | #428 + #376 |
| `Hooks/__tests__/useVoiceChat.test.tsx` | Pending approvals cleared on socket close. | #428 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| **P0** | Integration | Approve / deny / timeout / stale through the **voice WebSocket** with the real orchestrator: approve → tool runs once and `tool_result` arrives; deny → tool not invoked and the assistant says so; timeout (set `approval_timeout_seconds` low) → `approval_timeout` and spoken failure, no execution; stale (decision POSTed after the run was cancelled by barge-in/stop) → 404/422 surfaced in `LiveCallPanel`, no execution. |
| **P0** | Integration | Spoken "yes, approve it" while a card is pending never resolves the approval (security invariant from plan 183). |
| **P0** | Integration | Disabled tool (`ToolRegistry.is_enabled` false) requested from a voice turn is not offered/executed and produces a spoken, non-JSON explanation. |
| P1 | Unit | Approval wait does not hold the voice worker thread for 300 s such that `stop` or a disconnect cannot cancel (keepalive is tested for typed chat; assert for voice). |
| P1 | Unit | `_event_payload` handles both dict and dataclass `OrchestratorEvent` payloads for every kind (`delta`, `text_delta`, `tool_call`, `tool_result`, `cancelled`, `error` with `run_capacity_reached`). |
| P2 | Frontend | Approval card cross-workspace: decision POST for a run in another workspace is rejected and shown as unavailable. |

### (c) Manual scenarios

1. **Docker — approve.** With a tool that requires approval enabled (e.g. a file write in the
   current workspace), say "Create a note called voice-test with the text hello." Expected: card in
   LiveCallPanel with arguments expanded, assistant does not claim success yet, Approve → tool runs,
   assistant confirms, result visible in chat.
2. **Deny.** Repeat and press Deny. Expected: no file created, assistant says it was not done.
3. **Timeout.** Repeat and wait past the approval timeout (lower it in a dev build). Expected: card
   resolves as timed out, nothing executed, call still usable.
4. **Stale.** Trigger a card, then barge in / press Stop, then click Approve on the stale card if
   still visible. Expected: card cleared on Stop; if clicked, "approval unavailable" shown; nothing
   executed.
5. **Spoken approval.** With a card pending, say "Yes, I approve." Expected: card still pending.
6. **Disabled tool.** Disable the tool in settings, ask for the same action. Expected: no card, no
   execution, spoken explanation.
7. **Native.** Repeat 1 and 4 under `MLX_BACKEND=1` with a local text model.

### (d) Edge cases

Approve after timeout, double-click approve, approve after disconnect, approval for a tool whose
definition changed (session grant bound to reviewed definition), very long or HTML-bearing
arguments, multiple tool calls in one turn, tool output containing text that would be harmful to
speak (must not reach TTS).

---

## 8. GPT-Live delegation to the tool catalog (#376)

Code: `app/models/live_voice.py` (`tools_enabled: bool = False`), `app/services/live_voice.py`,
`Utils/liveVoiceSession.ts` (delegation ID dedupe, one task at a time, bounded
`session.commentary.append`), `Hooks/useLiveTools.ts` (separate chat per call with
`memory_enabled: false`, `agenticMode: false`), `Components/LiveCallPanel.tsx`.

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `tests/api/test_live_voice_api.py` | `test_tool_delegation_is_opt_in_and_retains_application_approvals`, credentials stay server-side, provider errors not exposed. | main + #376 |
| `Utils/__tests__/liveVoiceSession.test.ts` | Delegates transcript once and speaks the result with the same ID, requires a user transcript, rejects a second concurrent task, aborts on hangup and suppresses late result, tool failure keeps call alive without leaking internals, bounded Unicode results. | main + #376 |
| `Hooks/__tests__/useLiveTools.test.tsx` | Real chat stream for catalog tools, reuses the voice task chat, no success/retry on failure, cancels backend stream on close, explicit approval decisions, local live delegation aborts on close. | #428 + #376 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| **P0** | Integration | **Local-Only / Incognito posture blocks GPT-Live.** `privacy_mode == "local_only"` (and chats with `local_only_taint`) must refuse `/api/v1/voice/live/session` and online STT/TTS (`whisper`, `openai`) on `/stream`, `/upload`, `/transcribe`. None of `voice.py`, `live_voice.py`, `stt.py`, `tts.py`, or `dictation.py` reads `privacy_mode`; only agent creation calls `enforce_online_inference_policy`. Either add enforcement or document why voice is exempt; this needs a test either way. |
| P1 | Integration | Delegation chat is created in the active workspace and is memory-off server-side (stored settings), not only by client request body. |
| P1 | Frontend | Approval card from a delegated task survives the GPT-Live transcript stream re-rendering and is cancelled on hangup (both asserted separately; add the combined case). |
| P2 | Integration | Delegated task hitting `run_capacity_reached` is spoken as "busy" and not retried automatically. |

### (c) Manual scenarios

1. **Docker with `OPENAI_API_KEY` (paid).** Start GPT-Live, ask "What files are in my workspace?"
   Expected: delegation runs through the normal chat stream, tool activity visible, spoken answer
   only after the tool result.
2. **Approval from GPT-Live.** Ask for an approval-gated action. Expected: on-screen card; spoken
   consent ignored; Approve executes once; Deny reports not done.
3. **Hangup mid-task.** Hang up while the delegated task is running. Expected: backend stream
   cancelled, pending approval cancelled, no late spoken result if the call is restarted.
4. **Memory.** After the call, check Memory. Expected: nothing from the delegated chat stored.
5. **Local-Only.** Set workspace privacy to Local-Only and try to start GPT-Live. Expected (once
   enforced): blocked with the privacy policy message; today, record the actual behaviour.

### (d) Edge cases

Duplicate delegation IDs, delegation with no new user transcript, second task while one is
pending, result larger than the commentary bound, tool failure, provider timeout, hangup during
approval.

---

## 9. Local live voice relay (Moshi / external WebSocket)

Code: `app/services/local_live_voice.py` (`GEIST_MAX_LOCAL_LIVE_VOICE_SESSIONS`, default 1,
close 1013), `/api/v1/voice/live/local`, `Utils/localVoiceSession.ts`, Moshi worker.

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `tests/services/test_local_live_voice.py` | Private Moshi default, configurable audio/catalog, invalid config fails closed, real upstream relay with captions and disconnect close, malformed upstream generic error, invalid browser audio not forwarded, readiness timeout, disconnect cancels pending upstream, audio format must match, idle/total limits, Unicode captions. | main |
| `tests/services/test_moshi_voice.py` | Platform/runtime guards, worker release on disconnect, slow inference ends call, disconnect during model load terminates worker. | main |
| `tests/services/test_voice_gaps.py` | `test_local_live_voice_relay_slot_cap`. | #428 |
| `Utils/__tests__/audioSessions.test.ts`, `Utils/__tests__/localVoiceProcessor.test.ts` | Local voice socket audio/captions, stalled audio closed, model-load cancellation, playback overrun. | main |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| P1 | Frontend | `localVoiceSession.ts` shows a "busy" message for close code 1013 instead of "Local voice call ended." |
| P2 | Integration | Slot released after readiness timeout and after malformed upstream (cap test covers the happy path). |

### (c) Manual scenarios

1. **Native — Moshi.** `make run MLX_BACKEND=1`, start a local live call, talk for 30 s. Expected:
   captions both roles, audio returned, clean hang-up.
2. **Slot exhaustion.** Start a local live call in tab A, then in tab B. Expected: tab B is refused
   with a busy message (1013); tab A unaffected; after A hangs up, B can start.

### (d) Edge cases

Second tab (1013), disconnect during model load, upstream never ready, sample-rate mismatch.

---

## 10. Concurrency caps and concurrent chat + voice

Code: `voice.py` `_acquire_voice_stream_slot` (`GEIST_MAX_VOICE_STREAM_SESSIONS`, default 2, 1013 on
`/stream`, 503 on `/upload`), `local_live_voice.py` relay slot, `chat_orchestrator.py`
`RunControlRegistry` (`GEIST_MAX_CONCURRENT_CHAT_RUNS`, default 8, `RunCapacityError` →
`run_capacity_reached`; `RunAlreadyActiveError` for a second run in the same chat).

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `tests/services/test_voice_gaps.py` | `test_voice_stream_and_upload_concurrency_slot_caps`, `test_chat_orchestrator_run_capacity_cap`, `test_local_live_voice_relay_slot_cap`. | #428 |
| `tests/services/test_voice_websocket.py` | Slot released on disconnect during slow TTS. | #428 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| P1 | Integration | Regression guard for slot release on **every** exit path: setup failure after acquire (agent creation raises, TTS provider raises, privacy policy error), fatal error, normal stop. The release sits in a nested `finally` in `voice_stream` today, but only the disconnect path is tested, and a leaked slot returns 1013 until restart. The same test should assert the fatal `error` event does not echo internal exception text (`str(error)` is sent to the client). |
| P1 | Integration | Typed chat turn and voice turn in the **same chat**: whichever starts second receives a clear "chat already has an active run" message (voice: spoken/`error` event; typed: existing UI), and neither corrupts the other's history. |
| P1 | Integration | Typed chat turns in other chats plus voice turns count toward `GEIST_MAX_CONCURRENT_CHAT_RUNS`; at the cap the voice turn emits `run_capacity_reached` and the session stays open for retry. |
| P2 | Unit | Invalid/zero/negative env values clamp to defaults or `1` (`max(1, int(raw))`) for all three variables. |

### (c) Manual scenarios

1. **1013.** Set `GEIST_MAX_VOICE_STREAM_SESSIONS=1`, start a pipeline call in tab A, then tab B.
   Expected: B gets a busy message, A unaffected; end A, B succeeds.
2. **Chat + voice.** While a voice call is answering, send a typed message in a different chat.
   Expected: both complete. Then send a typed message in the **same** chat mid-voice-turn.
   Expected: clear "already active" message; voice turn unaffected.
3. **Run cap.** Set `GEIST_MAX_CONCURRENT_CHAT_RUNS=1`, start a long typed generation in chat X,
   speak in a voice call in chat Y. Expected: voice reports capacity reached; after X finishes,
   next spoken turn works.

### (d) Edge cases

Leaked slot after setup exception, cap env misconfigured, two tabs on the same chat, `/upload` 503
while `/stream` is at cap.

---

## 11. Workspace scoping, memory, and privacy settings on voice turns

Code: `voice.py` `_resolve_voice_turn_settings` (stored chat settings win; unknown chats default to
memory off and private; `workspace_id = get_default_workspace()`), `VoiceSessionService`
(`workspace_id`, `memory_enabled`, `memory_mode`, `folder_id`, `system_prompt_builder` with
`build_memory_context`), `Hooks/useVoiceChat.tsx` and `Utils/pipelineVoiceSession.ts` (send
`memory_enabled`, `memory_mode`, `folder_id`), `Components/ChatPrivacyControls.tsx` (Incognito =
`privacy_mode === 'local_only' && !memoryEnabled`), `app/services/privacy_policy.py`.

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `tests/services/test_voice_turn_settings.py` | Stream uses default workspace and stored private chat settings, new chat uses client settings, new chat without settings defaults to private, upload uses stored settings, private chat stays private after a voice turn. | #428 |
| `Hooks/__tests__/useVoiceChat.test.tsx` | Sends memory settings; omits `folder_id` when none. | #428 |
| `tests/api/test_user_settings_api.py` | Settings API contract (touched for voice defaults). | #355 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| **P0** | Integration | Memory-disabled voice call: no memory rows written and `build_memory_context` returns nothing, for both `/stream` and `/upload`, with tools enabled. |
| **P0** | Integration | Private folder scoping: a voice turn in a chat with `folder_id=A` cannot retrieve memories from folder B or public memories when `memory_mode="private"`. |
| **P0** | Integration | Incognito / Local-Only: see section 8. Pipeline voice with `stt_provider=whisper` or `tts_provider=openai` in a Local-Only workspace or a `local_only_taint` chat must be refused. |
| P1 | Integration | Workspace scoping: `session_id` belonging to another workspace is rejected (today the workspace is always `get_default_workspace()`; assert that a foreign chat id cannot be used to read its history or settings). Needed before multi-principal (`plans/164-WORKSPACE-PRINCIPAL-MULTI-NODE.md`). |
| P2 | Frontend | Switching a chat to Incognito mid-call either ends the call or applies on the next turn, and the UI says which. |

### (c) Manual scenarios

1. **Memory off.** In a chat with Memory off, voice call: "Remember that my favourite colour is
   teal." End call. Expected: Memory page shows nothing new; a new chat cannot recall it.
2. **Private folder.** Chat in folder A with private memory; store a fact by voice; open a chat in
   folder B and ask by voice. Expected: not recalled in B; recalled in A.
3. **Incognito.** Enable Incognito (Local-Only + Memory Off). Try pipeline voice with Whisper
   (OpenAI) STT, OpenAI TTS, and GPT-Live. Expected: blocked or forced to local providers; record
   actual behaviour (see P0 gap).
4. **Native Incognito.** Under `MLX_BACKEND=1` with Vera + local Whisper, Incognito call works
   fully offline with Wi-Fi off.

### (d) Edge cases

Chat with no stored settings row, settings changed mid-call, folder deleted mid-call, Local-Only
enabled while a GPT-Live call is active.

---

## 12. Voice settings, selection, and model readiness UI

Code: `Components/VoiceSettings.tsx`, `Hooks/useVoiceSelection.ts`, `Hooks/useVoiceModels.tsx`,
`Components/EnhancedChatInput.tsx`, `AppShell.tsx`, `Chat.tsx`.

### (a) Existing tests

| File | Covers | Introduced by |
| --- | --- | --- |
| `Components/__tests__/VoiceSettings.test.tsx`, `Components/__tests__/VoiceSettings.gaps.test.tsx` | Dictation default, mode locking during session, catalog failure, installed local voices, readiness gating, external engine, STT/language/barge-in selection and fallbacks. | main + #355 + #428 |
| `Hooks/__tests__/useVoiceSelection.test.tsx` | Dictation default without catalog fetch, installed local default in StrictMode, GPT-Live before catalog, explicit selection persists, fallback when saved model unavailable on this architecture, fallback to GPT-Live with no local voice. | #355 |
| `AppShell.test.tsx`, `Chat.test.tsx`, `Components/__tests__/EnhancedChatInput.test.tsx` | Voice runtime and selection passed through; controls locked during recording. | #355 |

### (b) Gaps

| Priority | Type | Test that should exist |
| --- | --- | --- |
| P2 | Frontend | Settings defaults on a fresh profile per platform (Mac with Vera installed → pipeline Vera + local Whisper; Docker → dictation). |
| P3 | Frontend | Saved selection referencing a removed artifact falls back without starting a call. |

### (c) Manual scenarios

1. **Fresh profile defaults.** Clear local storage; open a chat in Docker and native. Expected:
   Docker defaults to dictation; native with Vera installed offers Vera; uninstalled options
   disabled with reasons.
2. **Selection lock.** Start a call and try changing STT/TTS. Expected: controls locked until the
   call ends.

### (d) Edge cases

Catalog fetch failure, artifact removed while selected, architecture change (shared profile across
machines).

---

## Cross-cutting edge-case matrix

| Priority | Edge case | Current automated coverage | Missing |
| --- | --- | --- | --- |
| **P0** | Tool delegation from voice: approve / deny / timeout / stale approval | Service-level timeout/stale in `test_tool_approvals.py`; voice gate surfaces in `test_voice_turn_settings.py`; UI in `LiveCallPanel.test.tsx` | End-to-end through `/stream` and GPT-Live with the real orchestrator (§7, §8) |
| **P0** | Spoken consent never approves | Prompt text in `useLiveTools.ts`; design invariant | Explicit test (§7) |
| **P0** | Disabled tools | `ToolRegistry.is_enabled` tested for chat | Voice path (§7) |
| **P0** | Incognito / Local-Only privacy | None for voice | Enforcement or documented exemption + tests (§8, §11) |
| **P0** | Memory-disabled voice calls | Settings resolution in `test_voice_turn_settings.py`; client sends memory-off in `useLiveTools.ts` | No-write assertion on memory store (§11) |
| **P0** | Private folder scoping | Settings passed through | Retrieval isolation (§11) |
| **P0** | Missing models / offline / no runtime downloads | Kokoro MLX/Misaki, MMS, Transformers Whisper are offline-safe and tested | `kokoro_pytorch`, CosyVoice2, faster-whisper, Parakeet fetch on cold cache (§2) |
| P1 | Slot exhaustion (1013) and slot leaks | Caps and disconnect release tested; release is in a `finally` | Regression test for setup-failure release; frontend 1013 messaging (§5, §9, §10) |
| **P0** | Client disconnect mid-LLM with real orchestrator | Fake-service disconnect tests | Real orchestrator run cancellation (§5) |
| **P0** | Barge-in mid-LLM | `test_voice_websocket.py` with fake service | Real orchestrator `RunAlreadyActiveError` race (§6) |
| P1 | Barge-in mid-TTS | TTS-chunk cancellation unit test | WebSocket-level no-stale-audio (§6) |
| P1 | Stop / reset | Control ack during inference, stop usable in UI | Reset ordering, stop during approval (§5) |
| P1 | Concurrent chat + voice | Run cap unit test | Same-chat collision, cap reached mid-call (§10) |
| P1 | Long audio >30 s | Adapter chunking for Transformers Whisper | 30 s forced boundary on `/stream`, OpenAI size limit (§3) |
| P1 | Language switching | MMS switch/fallback, routing | Concurrent sessions with different languages on shared MMS (§3) |
| P1 | Model download resume / verification | Extensive service tests | API-level voice artifact resume → readiness flip; remove during session (§1) |
| P1 | Workspace scoping | Default workspace used | Foreign `session_id` rejection (§11) |

## Risk-ranked gap backlog

Ordered by risk; each row is one PR-sized test addition. "Where" is the file the test should live
in (new or existing).

| Rank | Priority | Gap | Where |
| --- | --- | --- | --- |
| 1 | P0 | Local-Only / Incognito not consulted by voice STT/TTS/GPT-Live | `tests/services/test_voice_turn_settings.py`, `tests/api/test_live_voice_api.py` |
| 2 | P0 | Approve/deny/timeout/stale/spoken-consent through `/stream` with real orchestrator | `tests/services/test_voice_websocket.py` |
| 3 | P0 | Runtime downloads in `kokoro_pytorch`, CosyVoice2, faster-whisper, Parakeet | `tests/services/test_tts.py`, `tests/services/test_stt.py` |
| 4 | P0 | Memory-off and private-folder isolation for voice turns (no writes, no cross-folder recall) | `tests/services/test_voice_turn_settings.py` |
| 5 | P0 | Barge-in / disconnect with real `RunControlRegistry` (no `RunAlreadyActiveError`, run cancelled) | `tests/services/test_voice_websocket.py` |
| 6 | P0 | Disabled tool requested by voice | `tests/services/test_voice_gaps.py` |
| 7 | P1 | Frontend 1013 "busy" handling (pipeline + local live) | `Utils/__tests__/pipelineVoiceSession.test.ts`, `Utils/__tests__/audioSessions.test.ts` |
| 8 | P1 | Voice slot released on setup-failure paths (regression guard); fatal error text not leaked | `tests/services/test_voice_gaps.py` |
| 9 | P1 | Same-chat typed + voice collision; run cap mid-call | `tests/services/test_voice_gaps.py` |
| 10 | P1 | 30 s forced boundary on `/stream`; OpenAI Whisper size limit | `tests/services/test_voice_session.py`, `tests/services/test_voice_stt_adapters.py` |
| 11 | P1 | Concurrent MMS language sessions | `tests/services/test_voice_stt_adapters.py` |
| 12 | P1 | Voice artifact resume → readiness flip via API; remove during session | `tests/services/test_local_models.py` |
| 13 | P1 | Foreign `session_id` workspace rejection | `tests/services/test_voice_turn_settings.py` |
| 14 | P1 | Stop during approval; reset ordering | `tests/services/test_voice_websocket.py` |
| 15 | P1 | Shared model cache failed-load recovery | `tests/test_shared_model_cache.py` |
| 16 | P2 | Magpie worker crash mid-call, Silero reset state, echo gating between chunks, faster-whisper/Parakeet routing, STT artifact UI, settings defaults per platform | various (§2–§4, §12) |

## Release sign-off checklist (David)

Tick each item with the date, environment, and evidence (command output, log excerpt, or
recording path). An unticked P0 blocks release; an unticked P1 needs a written waiver.

**Automated**

- [ ] Docker backend suite passes:
  `docker compose exec backend bash -lc 'cd /opt/geist && PYTHONPATH=/opt/geist pytest tests/services/test_voice_session.py tests/services/test_voice_websocket.py tests/services/test_voice_gaps.py tests/services/test_voice_turn_settings.py tests/services/test_stt.py tests/services/test_vad.py tests/services/test_tts.py tests/services/test_local_tts_process.py tests/services/test_voice_stt_adapters.py tests/services/test_local_models.py tests/services/test_local_live_voice.py tests/services/test_moshi_voice.py tests/services/test_dictation.py tests/services/test_tool_approvals.py tests/services/test_approval_stream_lifecycle.py tests/api/test_live_voice_api.py tests/scripts/test_download_models.py tests/test_shared_model_cache.py -q'`
- [ ] Frontend suite passes: `VoiceSettings*.test.tsx`, `useVoiceSelection.test.tsx`,
  `useVoiceChat.test.tsx`, `useLiveTools.test.tsx`, `LiveCallPanel.test.tsx`,
  `pipelineVoiceSession.test.ts`, `liveVoiceSession.test.ts`, `audioSessions.test.ts`,
  `voicePcm.test.ts`, `VoiceButton.test.tsx`, `EnhancedChatInput*.test.tsx`, `Models.test.tsx`;
  `tsc --noEmit` clean.
- [ ] Python dependency audit and `npm audit --package-lock-only` clean for the `uv.lock` /
  lockfile changes in #355/#428.
- [ ] Backlog ranks 1–6 (all P0) have tests merged, or a written decision for each.

**Docker (`docker compose up -d`)**

- [ ] No error lines in `docker compose logs backend frontend` after startup; `curl -fsS
  http://localhost:3000` returns 200.
- [ ] Basic pipeline voice call works with the default providers; answer is persisted in chat.
- [ ] Stop mid-TTS, reset, and tab close all release the slot (a new call starts immediately).
- [ ] `GEIST_MAX_VOICE_STREAM_SESSIONS=1`: second tab gets a busy message, not a silent failure.
- [ ] Tool approval: approve, deny, timeout, stale, and spoken-consent scenarios (§7c 1–6).
- [ ] Memory-off and private-folder scenarios (§11c 1–2).
- [ ] Incognito / Local-Only behaviour recorded and matches the decision for backlog rank 1.
- [ ] Optional providers not in the lockfile report "runtime not ready" and cannot be forced.

**Native Apple Silicon (`make run MLX_BACKEND=1` + `make services`)**

- [ ] Fresh-data-dir Vera download, resume after kill, and tamper repair (§1c 1–3).
- [ ] Vera call with Wi-Fi off: no network or package-install attempt in logs (§2c 1).
- [ ] Local Whisper STT with language switching EN → ES → FR → EN (§3c 1).
- [ ] Barge-in mid-LLM and mid-TTS with laptop speakers (§6c 1–2); barge-in off ignores speech.
- [ ] Stop pressed during first-token MLX inference returns promptly (§5c 5).
- [ ] Moshi local live call and second-tab 1013 (§9c 1–2).
- [ ] Tool approval and stale-approval scenarios with a local text model (§7c 7).
- [ ] Incognito call fully offline with local providers (§11c 4).

**Browser**

- [ ] Chrome and Safari: correct pitch for 24 kHz and provider-specific sample rates.
- [ ] LiveCallPanel arguments display: expanded before approval, inert markup, long-argument
  expand, collapse after decision.
- [ ] No console errors during call start, stop, barge-in, approval, and hangup.

**GPT-Live (requires `OPENAI_API_KEY`, paid)**

- [ ] Delegated tool call with on-screen approval; spoken consent ignored (§8c 1–2).
- [ ] Hangup mid-task cancels the backend stream and approval; nothing stored to memory (§8c 3–4).
- [ ] If not run, record that paid validation was skipped and why.

**Linux + NVIDIA (optional)**

- [ ] Real Magpie utterance through the NeMo-Speech.cpp helper, or the provider remains marked
  unavailable in the catalog.

## Verification

Documentation only; no code or tests were changed. The test inventory was taken from the combined
`codex/voice-tool-calls` tree (which contains #355 and #428) by listing every `def test_*` in the
voice-related Python test files and every `it(`/`test(` case in the voice-related frontend test
files. Gaps marked "none for voice" were confirmed by searching `app/api/v1/endpoints/voice.py`,
`app/services/{voice_session,live_voice,stt,tts,dictation}.py`, and `adapters/` for
`privacy_mode`, `local_only`, and `enforce_`, and by reading the provider load calls for
`snapshot_download`, `from_pretrained`, `KPipeline`, and `WhisperModel`.
