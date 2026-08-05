#!/bin/zsh
# One-time, approval-gated runner for the 2026-08-06 frozen retune submission.

set -u

export PATH=/Library/Frameworks/Python.framework/Versions/3.14/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin

readonly REPO=${0:A:h:h}
readonly KERNEL=ahmedmobasher86/arc-agi-3-duck-retune
readonly EXPECTED_HASH=86f56b37d4978a5e42bb220c525b912c6340be2c1658114a855018f7fc0e3096
readonly TARGET_EPOCH=$(date -u -j -f '%Y-%m-%d %H:%M:%S' '2026-08-06 00:05:00' '+%s')
readonly MESSAGE='Frozen retune-only exploratory arm [retune-v1-86f56b37]: plain base duck plus vLLM KV reservation 65536->40960 and adaptive raise-only per-game runtime. Model, prompt, sampling, concurrency and game list unchanged. PURPOSE: screen the throughput hypothesis against base-v2 n=8 mean 0.929 sd 0.195. Only a score outside 0.69-1.27 is individually actionable; an in-band draw is inconclusive.'

cd "$REPO" || exit 90

printf '[armed] frozen retune v1 target=2026-08-06T00:05:00Z current=%s\n' \
  "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"

while (( $(date -u '+%s') < TARGET_EPOCH )); do
  sleep 30
done

printf '[preflight] starting at %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
attest_dir=$(mktemp -d /tmp/arcagi3-retune-submit.XXXXXX) || exit 91
kaggle kernels pull "$KERNEL" -p "$attest_dir" -m || exit 92
attest_nb=$(find "$attest_dir" -maxdepth 1 -name '*.ipynb' -print -quit)

if [[ -z "$attest_nb" ]]; then
  print -u2 '[abort] pulled kernel contains no notebook'
  exit 93
fi

attest_hash=$(
  jq -jr '.cells[] | select(.cell_type=="code") | (.source | if type=="array" then join("") else . end), "\n"' \
    "$attest_nb" | shasum -a 256 | awk '{print $1}'
)

if [[ "$attest_hash" != "$EXPECTED_HASH" ]]; then
  printf '[abort] remote hash mismatch: got=%s expected=%s\n' \
    "$attest_hash" "$EXPECTED_HASH" >&2
  exit 94
fi

attest_status=$(kaggle kernels status "$KERNEL" 2>&1)
if [[ "$attest_status" != *COMPLETE* ]]; then
  printf '[abort] kernel not COMPLETE: %s\n' "$attest_status" >&2
  exit 95
fi

printf '[preflight] identity and COMPLETE verified: %s\n' "$attest_hash"

exec python3 scripts/submit_gated.py \
  --kernel "$KERNEL" \
  --version 1 \
  --notebook submission/_duck_retune/duck-retune.ipynb \
  --message "$MESSAGE"
