# Project guidance, managed jobs and working files

## Scope

Provide project controls to the local operator in a saved chat. Keep controls local to the owning profile and chat. The workspace picker remains the authority for the root. A different root must never inherit trust, file snapshots, approval or live handles. Leave agent permissions, task limits and backend isolation in force.

## Data and lifecycle

- A project preference row records the chat, canonical root identity, trusted directory and guidance revision, the most recent contributing files, selected tracked files and count limit. Use the existing encrypted column types for private payloads. Do not persist guidance content in transcripts.
- Discover AGENTS.md from the selected root down to the chosen relative directory, falling back to CLAUDE.md at each level. Present the bounded text, order and truncation before approval. A changed tree needs a new review. Treat all file content as untrusted context, scoped to the corresponding subtree.
- For opted-in interactive turns, save bounded preimages of selected Git-tracked text files before the model can act. Exclude sensitive, binary, oversized, linked and untracked paths. Allow restore only for a matching write receipt from a file tool. Treat changes during a terminal command as conflicts because an editor may have saved the file at the same time. Require a fresh impact preview and explicit file selection for restore. Rotate old records and remove them when their chat is deleted.
- An in-memory service owns approved interactive jobs. Bind unguessable handles to the profile, chat, root and originating run. Bound concurrency, lifetime, input, waiting, retained output and finished history. Stop on cancellation, failure, root or chat removal, and service shutdown. No reattachment on restart. Count unconfirmed stops for the desktop shell.
- Recheck the directory identity of running jobs even when nobody opens the project panel. On Windows use kill-on-close job objects. On POSIX launch the approved backend unchanged inside a separate process group supervised by a small guard. Its private socket closes on server exit independently of the command's stdin. The guard terminates the group on disconnect, deadline or foreground exit and acknowledges cleanup. A Docker job also has a deadline inside the container.

## Interfaces

- Expose local operator routes under the workspace router for guidance review and trust, coverage and retention, checkpoint history, impact preview, selective restore and live jobs. A tool approval is required for a new process. Never accept a command through a management endpoint.
- Offer terminal tools through the existing registry and policy layer. Retain sandbox selection and command policy. Make polling, waiting, input and termination available only to the owning chat.
- Mount a React project panel for chat selection, root binding, guidance inspection, file coverage, selective recovery and job management. Report precise unavailable states without leaking file contents from another scope.

## Validation

Exercise ownership and authority boundaries, content and root revocation, scope, truncation, sensitive paths, bounded logs, cancellation, restart, process cleanup, concurrent changes, conflicting restores and migration replay. Check API contracts, rendered controls, focused existing workspace and chat tests, types, formatting and lint. Use synthetic inputs and isolated temporary state.
