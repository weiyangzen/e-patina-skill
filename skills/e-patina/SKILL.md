---
name: e-patina
description: Apply electronic patina to one local image with a fixed flawed YUV path, heavy 4x4 DCT quantization, and one of five rarity keywords that map to preset repeat counts. Use when the user asks for 电子包浆 with keywords like 普通包浆, 稀有包浆, 史诗包浆, 传说包浆, or 神话包浆.
---

# E-Patina

Use this skill for one still image at a time.
The script always shrinks the image until its short side is `128`, runs a flawed fixed-point YUV conversion, applies heavy `4x4` DCT quantization, restores RGB, and then scales the result up `2x` with nearest-neighbor filtering.

## Workflow

1. Confirm the single input image path.
2. Pick one level keyword:
   `普通包浆`, `稀有包浆`, `史诗包浆`, `传说包浆`, or `神话包浆`.
3. Run `scripts/apply_e_patina.py` with the image path and the level keyword.
4. Report the output path and the mapped repeat count.

## Command

```bash
python3 skills/e-patina/scripts/apply_e_patina.py \
  /absolute/path/to/input.png \
  --level 传说包浆
```

## Level Mapping

- `普通包浆` -> `1`
- `稀有包浆` -> `2`
- `史诗包浆` -> `3`
- `传说包浆` -> `6`
- `神话包浆` -> `9`

The user-facing trigger is the level keyword, not a raw `times` parameter.

## Notes

- This skill accepts one image per run.
- The floor step is fixed at `4.0`.
- The working short side is fixed at `128`.
- The final output size is `2x` the processed working image, not the original source size.
- The implementation intentionally keeps the low-precision `8-bit fixed-point + >>8` conversion error.
