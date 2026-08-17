# Qwen3.8 R1 public-synthetic capture protocol

This is the safe launcher for the preregistered 10-prompt × 3-seed × 4-arm
request replay. It contains only invented public content. It does not use the
official development games, protected prompts, Kaggle, a persistent Modal
deployment, or a persistent Modal secret.

The assay is an off-policy transport/truncation screen. It can kill an arm; it
cannot promote one without R2 behavioral evidence.

## Frozen public corpus

`offkaggle.qwen38_r1_capture` generates exactly ten requests. The requests
cover five closed synthetic game IDs, five first and five continuation turns,
all four prompt-length quartiles, five inspect and five act phases, the exact
scored Python tool declaration, native tool-call history, and two copies of a
tiny audited PNG. A separate public-synthetic allowlist authority binds every
string and image-bearing request. A separate token-ID authority explicitly
allows reversible native token IDs for this public corpus only.

The output bundle contains only public material and one-way/public
commitments:

- `corpus.json`
- `public-synthetic-authority.json`
- `token-id-capture-authority.json`
- `receipt-public-key.json`
- `replay-manifest.json`
- `parent-anchor.json`

The raw run challenge, Ed25519 private seed, and bearer never enter these
files, stdout, or command-line arguments.

## One ephemeral session

Run from the promotion worktree under zsh. Do not enable shell tracing. The
three secret values below exist only in the parent shell and the Modal
container's ephemeral secret environment.

```sh
R1_PARENT="$(mktemp -d)"
R1_BUNDLE="$R1_PARENT/bundle"
R1_TRACE="$R1_PARENT/trace"
R1_RUN_CHALLENGE="$(openssl rand -hex 32)"
export ARC3_REPLAY_RECEIPT_PRIVATE_KEY="$(openssl rand -hex 32)"
export ARC3_R1_BEARER_TOKEN="$(openssl rand -hex 32)"

modal serve -n arc3-qwen38-r1-capture-session \
  offkaggle/modal_qwen38_r1_capture.py &
R1_MODAL_PID=$!
```

`modal serve` prints one `-dev.modal.run` URL. It is an ephemeral app session;
do not use `modal deploy`. Copy that URL, append `/v1`, and keep the value in
the same shell. Starting the server before the URL-bound manifest is safe: no
replay client networking occurs until after the manifest and offline
preflight exist.

```sh
R1_ENDPOINT='https://COPY-THE-PRINTED-DEV-URL.modal.run/v1'

R1_ANCHOR_JSON="$(
  .venv/bin/python -m offkaggle.qwen38_r1_capture --prepare \
    --output-dir "$R1_BUNDLE" \
    --endpoint "$R1_ENDPOINT" \
    --run-challenge-fd 3 \
    --receipt-private-key-fd 4 \
    3< <(printf '%s' "$R1_RUN_CHALLENGE") \
    4< <(printf '%s' "$ARC3_REPLAY_RECEIPT_PRIVATE_KEY")
)"

R1_MANIFEST_SHA="$(
  printf '%s' "$R1_ANCHOR_JSON" | python3 -c \
    'import json,sys; print(json.load(sys.stdin)["manifest_sha256"])'
)"

.venv/bin/python -m offkaggle.qwen38_r1_capture --preflight-only \
  --output-dir "$R1_BUNDLE" \
  --expected-manifest-sha256 "$R1_MANIFEST_SHA"
```

Keep `R1_ANCHOR_JSON`, `R1_MANIFEST_SHA`, and `R1_RUN_CHALLENGE` in the parent
shell. In particular, do not recompute the expected manifest digest from the
bundle after preparation.

After the offline preflight reports the identical parent anchor, run the
entire 120-response capture in one local process and one signed server
session:

```sh
.venv/bin/python offkaggle/qwen38_replay_trace.py --capture-all \
  --manifest "$R1_BUNDLE/replay-manifest.json" \
  --expected-manifest-sha256 "$R1_MANIFEST_SHA" \
  --corpus "$R1_BUNDLE/corpus.json" \
  --public-synthetic-authority \
    "$R1_BUNDLE/public-synthetic-authority.json" \
  --trace-dir "$R1_TRACE" \
  --endpoint "$R1_ENDPOINT" \
  --run-challenge-fd 3 \
  --bearer-token-fd 4 \
  3< <(printf '%s' "$R1_RUN_CHALLENGE") \
  4< <(printf '%s' "$ARC3_R1_BEARER_TOKEN")
```

Externally retain the final commitment digest printed by `--capture-all`.
Then stop the ephemeral app immediately and clear the parent secrets:

```sh
kill "$R1_MODAL_PID"
wait "$R1_MODAL_PID" 2>/dev/null || true
unset ARC3_REPLAY_RECEIPT_PRIVATE_KEY ARC3_R1_BEARER_TOKEN R1_RUN_CHALLENGE
```

If the local `modal serve` process is lost, stop the session by its displayed
app ID before retrying. Never reuse a challenge or partially populated trace
directory; create a fresh parent directory, challenge, signing seed, bearer,
and bundle.
