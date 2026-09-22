"""Single-card training path for the served Flash-Next NVFP4 checkpoint (2026-09-22).

Experts stay frozen in their NVFP4 storage and are dequantised on the fly; only the bf16 attention /
linear-attention tensors carry LoRA. See docs/research-2026-09-22/PLAN-flashnext-single-card-lora.md.
"""
