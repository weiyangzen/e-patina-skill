# Parameter Guide

This skill no longer exposes a raw repeat count.
It exposes five rarity keywords that map to fixed repeat counts:

- `普通包浆` -> `1`
- `稀有包浆` -> `2`
- `史诗包浆` -> `3`
- `传说包浆` -> `6`
- `神话包浆` -> `9`

The processing path is fixed:

1. Scale the input so its short side becomes `128`.
2. Convert RGB to YUV with the flawed `8-bit fixed-point + >>8` path.
3. Floor `Y`, `U`, and `V` using a fixed step of `4.0`.
4. Apply heavy `4x4` DCT quantization to `Y`, `U`, and `V`.
5. Convert back to RGB with the same low-precision path.
6. Repeat according to the mapped rarity level.
7. Scale the final result up `2x` with nearest-neighbor filtering.
