# Paired messaging and signed events

## Ownership and activation

Geist owns the adapters, signing keys, data policy and execution. The local
operator manages one profile at a time in Connections. The desktop can read
`GET /api/v1/connections/status` and post to `/disconnect` or `/events/stop`
under that prefix. The status response contains only a version, booleans and
a count. Neither app startup nor a saved configuration opens a socket or
starts Telegram polling. A user starts each worker separately, for this
app session. Profile changes never reassign an existing worker.

The migration adds `channel_pair`, `channel_receipt`, `event_source` and
`routine_event` as local state. Bot tokens and event keys are stored through the
credential backend. Pair destinations use the existing at-rest encryption type.
The ledgers keep IDs, hashes, timestamps and outcomes. Original results and
conversations remain in chat history. A disconnect or source revocation removes
local authority before attempting credential cleanup.

## Telegram pilot

Use a dedicated bot. The adapter uses the
[Telegram Bot API](https://core.telegram.org/bots/api#getupdates) on its fixed
HTTPS origin. It checks bot identity, then reads updates on request. It never
changes webhook settings. In the bot's private chat the user sends a random,
single-use pairing command valid for five minutes. Geist verifies sender and
chat identity, excludes groups, bots and forwarded messages, then requires
local confirmation of the recipient and topic. One bot may belong to only
one profile.

Only Standard privacy mode allows Telegram traffic. Review a completed
routine result as plain text or a generated UTF-8 `digest.txt` up to 64 KiB.
The preview covers the first public routine answer, excluding follow-ups,
private folders, local-only content and deleted results. Approval binds the
exact text, format, profile, receipt and destination for five minutes.
The server reopens the result and validates the binding before dispatch.
No endpoint accepts an arbitrary path, URL, recipient or replacement digest.

Enabling private replies lets a paired sender ask the local model a text
question. There are no tools, memory retrieval, online model calls or file
downloads from Telegram. The worker accepts fresh messages from the confirmed
private topic, runs under the owner's profile and stores the thread with
memory disabled. Its bounded context includes only prior replies delivered to
that pair and their matching questions. Session exclusions apply to the full
transcript before filtering for paired replies. Respect the smaller of the
session budget and the channel limit. Omit local follow-ups and summaries, and
stop for any unresolved interruption. Recheck the thread after inference and
before sending. Eight requests per minute are allowed. Rate limits pause
polling for one minute. A temporary credential or network failure backs
off from one second to one minute. An empty reply skips that reserved
message. The worker then continues polling. A change to the approved
destination, privacy or context stops the worker for operator review.

A unique reservation commits before inference or delivery. Retries and
replays cannot duplicate a chat turn or a network send. If Telegram accepted
a request but its response was lost, the receipt remains uncertain. Check the
private conversation manually. Geist will never automatically repeat that
attempt. Recheck privacy and pairing after credential unlock for every poll
or send. Each profile serializes its own deliveries. A slow provider cannot
hold up another profile or prevent disconnect. Disconnect cancels pending
pairing and blocks queued deliveries. It cannot recall a request already
handed to the provider.

## Signed local fixture

1. Enable an approved routine. In Connections choose the sender, event type
   and routine, inspect the approved settings, and authorize the source.
2. Save the signing key when displayed. Start the listener explicitly and use
   the displayed URL on `127.0.0.1`. The port can change after a restart.
3. POST UTF-8 JSON with a single content length, media type
   `application/json`, and at most 16 KiB. The following Python fragment takes
   the displayed source ID and secret as arguments. It constructs a synthetic
   fixture without contacting a service.

```python
import hashlib
import hmac
import time


def fixture(source_id, signing_key):
    raw = b'{"sender":"local.fixture","type":"report.ready","id":"report-42"}'
    stamp = str(int(time.time()))
    signed = f"v1.{source_id}.{stamp}.".encode("ascii") + raw
    mac = hmac.new(signing_key.encode("utf-8"), signed, hashlib.sha256)
    return raw, {
        "Content-Type": "application/json",
        "X-Geist-Timestamp": stamp,
        "X-Geist-Signature": "v1=" + mac.hexdigest(),
    }
```

The listener verifies the source, sender, event type, signature and a
five-minute freshness window. It discards optional `data` and rejects unknown
fields. Unique IDs are retained for the source lifetime. Each source allows
eight requests a minute, 32 pending events and 10,000 total accepted IDs.
Rotate the source to reset its ledger. Each profile can have eight sources.

A 202 response means queued. A duplicate returns 409. The existing scheduler
honors pause, concurrency, timeout, cancellation and approval rules. Its claim
links the receipt to one run transactionally, preserving all scheduled slots.
It rechecks the routine's prompt, tool grants, recipients, skill version,
accounts and source binding before dispatch. Changing those settings requires
a new authorization. Pending events expire after 15 minutes. Stopping the
listener closes the port and interrupts the current socket immediately.
An in-flight request must pass a freshness, stop and
source check after credential unlock before it can enter the queue. Revoking
a source also prevents further dispatch of its queued work.

## Validation

Exercise the API, real ephemeral loopback socket, duplicate races, restart
behavior, profile isolation and provider contract with
`tests/api/test_connections.py`, `tests/api/test_messaging_isolation.py`,
`tests/api/test_event_listener.py` and
`tests/services/test_telegram_channel.py`. Run the client
`ConnectionsPanel` suite for explicit pairing, approval, revocation and
one-time signing key handling. The tests use synthetic secrets and adapters.
