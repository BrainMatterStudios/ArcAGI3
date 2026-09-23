#!/bin/bash
# Daily slots, v2 (Ahmed 2026-09-23 "prepare the step50 kernel for submission tonight"): 2026-09-24 00:02Z =
# arc3-fn-serve v1 (tuned step-50 brain, first private-set read); 09-25..09-30 00:02Z = yield900 draws as before
# (svid 347926973). Oct-1 reserved for the absorbed release. Replaces daily_yield900.sh (killed 09-23 19:1xZ).
cd /Users/ahmed/Documents/ArcAGI3
LOG=scratchpad/daily_yield900.log
wait_until() { while [ "$(date -u +%Y-%m-%dT%H:%M)" \< "$1" ]; do sleep 60; done; }
fire_tuned() {
  local day="$1"
  local MSG="TUNED BRAIN DRAW #1 (${day}) arc3-fn-serve v1 [FIRST FINE-TUNED Flash-Next ever served: keithtyser V14 flown notebook byte-identical + ONE inserted cell that assembles /kaggle/working/model_tuned = the pinned NVFP4 snapshot with its 4 bf16 attention shards rewritten by our LoRA merge (r=8, step 50 of leg 1, 400 own winning turns, held-out NLL 0.98->0.79); serving = keith's recipe with 3 constants patched (manifest 84a96308..., dataset arc3-fn-serving-bundle); kernel_sources arc3-fn-merge v2]. WHY: model axis G5 (docs/research-2026-09-22/PLAN-flashnext-single-card-lora.md): commit run 09-23 played 25 games at 31 lv, 56 req/game, MTP acc 64.8 pct (base 59.9) -> the served path is proven; this slot is the first private-set read of a tuned brain. READING RULE (pre-registered): ERROR = the assembled checkpoint does not survive the scored box (fix before leg-2 draws); 2.0-4.7 = in band, no verdict at step 50 (banked as tuned-family draw #1); > 4.7 or < 2.0 = pull the commit log before reading. Ahmed's go 09-23 (\"prepare the step50 kernel for submission tonight\")."
  echo "=== firing TUNED ${day} $(date -u +%FT%TZ)" >> $LOG
  nice -n 5 .venv/bin/python scripts/submit_gated.py --kernel ahmedmobasher86/arc3-fn-serve --version 1 \
    --notebook submission/_fn_serve/push/arc3-fn-serve.ipynb --message "$MSG" \
    --not-after "${day}T23:30:00Z" >> $LOG 2>&1
  echo "=== rc=$? TUNED ${day} $(date -u +%FT%TZ)" >> $LOG
}
fire_yield() {
  local day="$1"
  local MSG="YIELD900 DAILY DRAW (${day}) arc3-keith-yield900 v1 [BYTE-IDENTICAL to subs 56080757 (4.31), 56088705 (2.45), 56111215 (4.01), 56184013 (3.07); svid 347926973; flown base keithtyser V14 byte-copy on Flash-Next NVFP4 + ONE knob LOCAL_ANALYZER_YIELD_SECONDS 60 -> 900]. WHY: review 2026-09-20 D1 (docs/research-2026-09-20/REVIEW-2026-09-20-field-shift-and-path.md) — five slots 09-16..20 went unused; every slot is a locked private-set draw and yield900 is the fallback final (n=4 mean 3.46 sd 0.86 vs v4 2.85). READING RULE: a draw of a known config; 2.0-4.7 in band, banked into the family mean the endgame selects by; no lever verdict. Ahmed's go 2026-09-20 18:40Z."
  echo "=== firing ${day} $(date -u +%FT%TZ)" >> $LOG
  nice -n 5 .venv/bin/python scripts/submit_gated.py --kernel ahmedmobasher86/arc3-keith-yield900 --version 1 \
    --notebook submission/_keith_copy/push_yield900/arc3-keith-yield900.ipynb --message "$MSG" \
    --not-after "${day}T23:30:00Z" >> $LOG 2>&1
  echo "=== rc=$? ${day} $(date -u +%FT%TZ)" >> $LOG
}
echo "=== loop v2 armed: TUNED 2026-09-24T00:02Z, yield900 09-25..30 ($(date -u +%FT%TZ))" >> $LOG
wait_until "2026-09-24T00:02"; fire_tuned "2026-09-24"
for d in 25 26 27 28 29 30; do
  day="2026-09-${d}"; echo "=== armed for ${day}T00:02Z ($(date -u +%FT%TZ))" >> $LOG
  wait_until "${day}T00:02"; fire_yield "$day"
done
echo "=== daily loop v2 finished $(date -u +%FT%TZ)" >> $LOG
