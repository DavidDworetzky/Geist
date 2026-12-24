# Dedicated inference hosting

The native launcher switches between the normal Geist application and a loopback-only operator console. It drains normal requests and stops the normal application lifespan before starting a separate inference process. Pitchblend-managed launches wait for a sync-suspension acknowledgement. The inference process resolves a single installed artifact, exposes authenticated OpenAI-compatible model and completion routes, and uses runner model turns directly. Only the initiating application performs memory retrieval, persistence, or tool execution.

Use the host certificate fingerprint as its durable identity and DNS-SD only for discovery. Verify the certificate out of band before submitting the client-generated credential over pinned TLS. Host approval compares a code derived from that credential. Persist a digest on the host and keep the client credential out of frontend responses. Restrict pairing administration to the console. The client provider resolves trusted peer records locally and has no backup providers.

Verify a real native model against an unavailable database, separate operating-system processes, host shutdown and restoration, two-client isolation, pending and revoked credentials, and busy/error cleanup. Release qualification includes two-machine LAN discovery and Windows, Linux, and Apple Silicon runs.
