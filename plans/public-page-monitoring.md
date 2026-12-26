# Public page reads and routine inputs

A workspace operator can preview one public page with a single explicit request.
A saved routine needs separate approval for a new URL and for the optional routine
whose last successful result it will use. A preview never saves a baseline.
Neither option creates a tool available to an agent.

## Reading

Check the workspace privacy setting before DNS or HTTP. Resolve public HTTP and
HTTPS destinations once per hop, reject nonpublic answers, then connect directly
to a checked numeric address with the original HTTP host and TLS identity.
Allow only same-host redirects and no HTTPS downgrade. Limit time, redirects,
headers, response bytes and normalized text. Ignore scripts, styles, hidden
markup and embedded resources. Return plain text with its final URL, UTC read
time, byte count and content fingerprint. Do not render source markup.

## Scheduling and storage

Validate workspace ownership, approvals and the single predecessor edge under
a writer lock. Reject cycles and deletion of an active dependency. A changed URL
starts a fresh history. A page check stages data in memory. The run completion
transaction writes an encrypted page version only on the first successful read
or a confirmed summary of a changed page. An unchanged page skips the model.
A failed, stale or cancelled check preserves the baseline.

For a dependent run, read only the approved predecessor's original completed
turn in its owned saved chat. Recheck access and Local-Only restrictions. A
follow-up message must never become an input. Include bounded excerpts as
untrusted data and disable tools for any run with these sources.

## Verification

Use synthetic DNS and HTTP fixtures for address validation, TLS identity,
redirects, privacy, size and time limits. Exercise the approval boundary, source
ownership, cycle rejection, stale writes, successful and failed polls, and chat
access changes with a temporary SQLite database. Test the editor, one-time
preview and history as text-only React views.
