# Qwen3.8 R1 public-synthetic capture protocol v2

The capture is intentionally a single command. The orchestrator installs its
local and remote cleanup handlers before starting `modal serve`, creates all
three session secrets in memory, transfers capture secrets only through
inherited file descriptors, performs all 120 requests sequentially, verifies
the signed server attempt summary, and stops both the local serve process and
the ephemeral Modal app in a `finally` block.

```sh
python3 -m offkaggle.qwen38_r1_orchestrate \
  --output-dir /absolute/new/path/qwen38-r1-capture
```

Do not run the lower-level preparation, `modal serve`, or replay commands by
hand. A valid v2 final artifact requires the server-signed exact summary
`120 attempts / 120 successes / 0 errors / next_sequence 120`; any retry,
non-2xx response, interrupted response, or lost finalization response poisons
the session and requires a fresh output directory and a fresh ephemeral app.
Each request has a signed-manifest 300-second limit and the entire remote
session has a signed-manifest six-hour hard cost guard. Exceeding either limit
invalidates the session; it never authorizes a retry.

The printed `final_commitment_sha256` is the only completion anchor. The
bundle and trace contain public synthetic requests, exact token IDs, closed
diagnostics, Ed25519 receipts, and one-way commitments. They never contain the
run challenge, receipt private key, bearer token, response text, reasoning
text, tool source, or markup.
