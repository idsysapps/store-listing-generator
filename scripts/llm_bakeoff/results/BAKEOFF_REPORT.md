# LLM Bake-off Report

Generated: 2026-12-07T16:38:24.195455+00:00

| Leg | Label | Model | Pass | Total | Accuracy | Mean s | Mean tok/s |
|-----|-------|-------|------|-------|----------|--------|------------|
| vision | baseline | `qwen_vl_ocr` | 16 | 18 | 89% | 8.623 | 10.924 |
| vision | nano_vl | `qwen_vl_ocr` | 16 | 18 | 89% | 2.025 | 13.821 |
| text | baseline | `qwen38_briefs` | 5 | 5 | 100% | 91.932 | 11.702 |
| text | lightning | `qwen38_briefs` | 5 | 5 | 100% | 6.784 | 40.172 |

## Vision gate
- Baseline: 89% (16/18)
- Candidate (nano_vl): 89% (16/18)
- Gate (candidate >= baseline): **PASS**

## Text gate
- Baseline: 100% mean 91.932s / 11.702 tok/s
- Candidate (lightning): 100% mean 6.784s / 40.172 tok/s
- Gate (accuracy >= baseline AND faster): **PASS**

## Cutover recommendation
**GO** — both legs clear the gate on these fixtures.

## Notes
- Host: `dgx-static`. Temporary `docker run` swaps on `:8003`; production Qwen restored after the bake-off.
- Vision candidate: `nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1-FP4-QAD` (needed `pip install timm open_clip_torch` in the vLLM image).
- Text candidate: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` with `chat_template_kwargs.enable_thinking=False`. With thinking left on, Lightning burned tokens on chain-of-thought and failed JSON fixtures; with thinking off it matched Qwen quality and was ~13.5× faster wall-clock on this set.
- GB10 note: Lightning NVFP4 used Marlin weight-only FP4 (no native FP4 tensor cores); still ~40 tok/s vs Qwen ~12 tok/s.
- Shared product-mockup ARTWORK/PRODUCT misses are synthetic fixture ambiguity (both models). Lettering + OCR were solid on both.
- Next cutover step (not done here): dual-container compose — Lightning on briefs route, Nano-VL on vision route — plus wire `enable_thinking: False` for Lightning in `llm_client.py`.

## Failures
### baseline / vision
- `product_mockup_shirt` `artwork`: expected PRODUCT, got UNKNOWN
- `product_mockup_mug` `artwork`: expected PRODUCT, got ARTWORK

### nano_vl / vision
- `product_mockup_shirt` `artwork`: expected PRODUCT, got ARTWORK
- `product_mockup_mug` `artwork`: expected PRODUCT, got ARTWORK

