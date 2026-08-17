# Qwen3.8 R1 public-synthetic capture and analysis protocol v3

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

## Analysis schema v2 and evidence boundary

R1 is a signed transport, structure, and efficiency screen. The analyzer keeps
`direct_action_syntax_present` and
`phase_appropriate_action_regression_pp` visible because they are useful static
AST heuristics. Every occurrence is labeled `heuristic_diagnostic`, identifies
`static_python_ast_syntax` as its basis, and sets
`behavioral_ground_truth: false`. The
`phase_appropriate_action_regression` criterion always has status
`diagnostic_only`; it cannot kill, pass, select, or promote an arm.

Only these criteria participate in the R1 decision:

- kill: HTTP/parse/empty regression, native-Python-tool-call regression, or
  truncation;
- efficiency: median completion-token or latency improvement, plus P95 latency
  noninferiority.

The report therefore names eligible arms `r1_survivors_requiring_r2`, not R2
survivors or behavioral winners. Behavioral promotion requires R2
executed-game or behavioral-replay outcomes with an attested executed-action
trace. Static AST evidence cannot satisfy that gate, even when its heuristic
agrees with the prompt phase.
