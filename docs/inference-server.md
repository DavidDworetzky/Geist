# Use another Geist machine for inference

Use the native Geist desktop or run `uv run --locked geist serve --web-dir client/geist/build` from a checkout with the frontend built. The host controls are available on the loopback application origin. Install the model on the machine that will host it. In **Settings → Models and Providers → Inference servers**, choose the installed model and the host's LAN interface, then select **Start hosting**. Finish or cancel an active chat turn first. Keep the host status screen open. For a terminal-only host, run the following with the artifact ID and the host's own interface address:

```console
geist inference-server --model qwen3-4b-q4-k-m --host 192.168.1.20
```

The default HTTPS port is 8443. The host advertises on its selected interface after the model loads. On the initiating machine, open **Inference servers**, select **Find servers**, and choose the host. If multicast is unavailable, enter the host IP and port manually. Select **Inspect host** and compare the complete certificate fingerprint with the one on the host.

Select **Confirm pairing** on the client. Match its client code with the pending request on the host and approve it. In a host terminal, use `status` to list requests and `approve CLIENT_CODE` to approve one. Select **Confirm pairing** again on the client to use the host's model. Pairings survive restarts. After an address change, select the new address and confirm the existing host fingerprint. A changed fingerprint requires a fresh pairing.

The initiating machine prepares the prompt, including any enabled memory context, and runs approved tools. Only the supplied messages and tool descriptions go to the host. The host runs one generation at a time, releases native request state after each turn, and does not use the Geist conversation or memory database. Native model reloads can add latency on subsequent turns. Both machines must stay reachable until a response finishes.

Use **Stop hosting** to return the desktop to normal Geist. In the terminal, enter `stop` to exit, or `revoke CLIENT_CODE` to remove a client's authorization. On a managed Pitchblend desktop, hosting waits for Electron to acknowledge sync suspension. A wrapper without that handshake returns to normal operation.

## Reach a home model through Tailscale

Install and sign in to Tailscale on both machines. Use the native client
with its CLI and IPv4 interface enabled. In **Inference servers**, select
**Tailscale only** on the host, choose a model and start hosting. The terminal
equivalent uses the address printed by `tailscale ip -4` on the home machine.

```console
geist inference-server --model qwen3-4b-q4-k-m --tailscale --host 100.101.102.103
```

Allow only the intended client devices to reach the host on TCP 8443 (or
the selected port) in your [tailnet policy](https://tailscale.com/docs/reference/syntax/grants)
and host firewall. Check for broader overlapping grants. No public forwarding
is needed. The normal UI, host administration and model runtime remain local.

On the travel computer, choose **Tailscale only** and select the home device
or enter its MagicDNS name or Tailscale IPv4 address. The list shows visible
devices, including ones without Geist. Inspect the selected host and complete
the fingerprint and approval steps above before leaving. The saved model is
marked **Tailscale**. Try a prompt from a hotspot. Leave the host awake and
running. Local-Only and Strict ZDR restrictions still apply on the client.

The client checks the destination on every request and reuses Tailscale
status for up to two seconds per connection pool. If a status lookup fails
during hosting or a client connection, Geist retries it once and blocks
new requests until verification succeeds. A second failure, a confirmed
disconnect or a local identity change stops the host with status 1. Reconnect
and restart hosting. If the device or address changes, inspect it again
before use. Check the port and grants if inspection times out. Interrupted
turns require a new request.
To return to LAN, stop hosting and explicitly choose the LAN interface,
then inspect and confirm that destination on the client.

## Qualification

The deterministic host tests cover separate clients, authenticated routes, transient client-supplied context, tool results, failures, and cleanup. The opt-in native tests use a disposable profile, a hard link to an existing Qwen3 4B GGUF on the same volume, and the operator's staged llama.cpp runtime. Set `GEIST_TEST_INFERENCE_GGUF` and `GEIST_LLAMA_RUNTIME_ROOT` before running `pytest tests/test_inference_native.py`. For LAN qualification, repeat pairing on two physical machines, revoke the client during idle time, and repeat with multicast disabled. Verify actual MLX and llama.cpp generation on their respective native platforms before release.
