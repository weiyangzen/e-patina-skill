#!/usr/bin/env python3

import argparse
import math
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_FLOOR_STEP = 4.0
DEFAULT_WORKING_SHORT_SIDE = 128
DEFAULT_OUTPUT_SCALE_FACTOR = 2

LEVEL_PRESETS = {
    "普通包浆": {"times": 1, "slug": "ordinary"},
    "稀有包浆": {"times": 2, "slug": "rare"},
    "史诗包浆": {"times": 3, "slug": "epic"},
    "传说包浆": {"times": 6, "slug": "legendary"},
    "神话包浆": {"times": 9, "slug": "mythic"},
}

SUPPORTED_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

Y_R_COEFF = 77
Y_G_COEFF = 150
Y_B_COEFF = 29
U_R_COEFF = -43
U_G_COEFF = -85
U_B_COEFF = 128
V_R_COEFF = 128
V_G_COEFF = -107
V_B_COEFF = -21
R_V_COEFF = 359
G_U_COEFF = -88
G_V_COEFF = -183
B_U_COEFF = 454

QY = np.array(
    [
        [18, 24, 36, 52],
        [24, 36, 52, 68],
        [36, 52, 68, 84],
        [52, 68, 84, 100],
    ],
    dtype=np.float32,
)
QUV = np.array(
    [
        [22, 30, 44, 60],
        [30, 44, 60, 76],
        [44, 60, 76, 92],
        [60, 76, 92, 108],
    ],
    dtype=np.float32,
)

N = 4
C = np.zeros((N, N), dtype=np.float32)
for u in range(N):
    alpha = math.sqrt(1.0 / N) if u == 0 else math.sqrt(2.0 / N)
    for x in range(N):
        C[u, x] = alpha * math.cos(math.pi * (2 * x + 1) * u / (2 * N))
CT = C.T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply one-image electronic patina with fixed rarity levels, "
            "a flawed YUV path, and heavy 4x4 DCT quantization."
        )
    )
    parser.add_argument(
        "input",
        help="One input image path.",
    )
    parser.add_argument(
        "--level",
        required=True,
        choices=list(LEVEL_PRESETS),
        help="Rarity keyword that maps to a fixed repeat count.",
    )
    parser.add_argument(
        "--output",
        help="Optional output file path.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser.parse_args()


def run_command(command: list[str], *, input_bytes: Optional[bytes] = None) -> bytes:
    result = subprocess.run(
        command,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Command failed:\n"
            + " ".join(command)
            + "\n"
            + result.stderr.decode("utf-8", errors="replace")
        )
    return result.stdout


def resolve_input_path(raw_input: str) -> Path:
    input_path = Path(raw_input).expanduser().resolve()
    if not input_path.exists():
        raise SystemExit(f"Missing input file: {input_path}")
    if not input_path.is_file() or input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise SystemExit(
            f"Unsupported input: {input_path}\n"
            + "Supported extensions: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        )
    return input_path


def probe_size(input_path: Path) -> tuple[int, int]:
    output = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            str(input_path),
        ]
    ).decode("utf-8", errors="replace").strip()
    width_text, height_text = output.split("x", 1)
    return int(width_text), int(height_text)


def scaled_size(width: int, height: int, target_short_side: int) -> tuple[int, int]:
    if width <= height:
        new_width = target_short_side
        new_height = round(height * target_short_side / width)
    else:
        new_height = target_short_side
        new_width = round(width * target_short_side / height)
    return int(new_width), int(new_height)


def load_rgba_scaled(input_path: Path, width: int, height: int) -> np.ndarray:
    raw = run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-vf",
            f"scale={width}:{height}:flags=lanczos",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-frames:v",
            "1",
            "-",
        ]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 4))


def save_rgba(
    output_path: Path,
    rgba: np.ndarray,
    overwrite: bool,
    output_width: int,
    output_height: int,
) -> None:
    height, width, _ = rgba.shape
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-i",
        "-",
        "-frames:v",
        "1",
        "-vf",
        f"scale={output_width}:{output_height}:flags=neighbor",
    ]
    command.append("-y" if overwrite else "-n")
    command.append(str(output_path))

    run_command(command, input_bytes=rgba.astype(np.uint8, copy=False).tobytes())


def dct_quantize_channel(channel: np.ndarray, qtable: np.ndarray) -> np.ndarray:
    channel_f = channel.astype(np.float32)
    height, width = channel_f.shape
    blocks = channel_f.reshape(height // 4, 4, width // 4, 4).transpose(0, 2, 1, 3)
    tmp = np.einsum("ua,xyab->xyub", C, blocks)
    coeffs = np.einsum("xyub,bv->xyuv", tmp, CT)
    qcoeffs = np.round(coeffs / qtable)
    deq = qcoeffs * qtable
    tmp2 = np.einsum("au,xyuv->xyav", CT, deq)
    recon = np.einsum("xyav,vb->xyab", tmp2, C)
    rebuilt = recon.transpose(0, 2, 1, 3).reshape(height, width)
    return np.clip(np.rint(rebuilt), 0, 255).astype(np.float32)


def degrade_once(rgb: np.ndarray) -> np.ndarray:
    rgb_i = rgb.astype(np.int32)
    red = rgb_i[..., 0]
    green = rgb_i[..., 1]
    blue = rgb_i[..., 2]

    y = ((Y_R_COEFF * red + Y_G_COEFF * green + Y_B_COEFF * blue) >> 8).astype(
        np.float32
    )
    u = (((U_R_COEFF * red + U_G_COEFF * green + U_B_COEFF * blue) >> 8) + 128).astype(
        np.float32
    )
    v = (((V_R_COEFF * red + V_G_COEFF * green + V_B_COEFF * blue) >> 8) + 128).astype(
        np.float32
    )

    y = np.floor(y / DEFAULT_FLOOR_STEP) * DEFAULT_FLOOR_STEP
    u = np.floor(u / DEFAULT_FLOOR_STEP) * DEFAULT_FLOOR_STEP
    v = np.floor(v / DEFAULT_FLOOR_STEP) * DEFAULT_FLOOR_STEP

    y = dct_quantize_channel(y, QY)
    u = dct_quantize_channel(u, QUV)
    v = dct_quantize_channel(v, QUV)

    y_i = np.floor(y).astype(np.int32)
    u_i = np.floor(u).astype(np.int32) - 128
    v_i = np.floor(v).astype(np.int32) - 128

    red = (256 * y_i + R_V_COEFF * v_i) >> 8
    green = (256 * y_i + G_U_COEFF * u_i + G_V_COEFF * v_i) >> 8
    blue = (256 * y_i + B_U_COEFF * u_i) >> 8

    rebuilt = np.stack((red, green, blue), axis=-1)
    return np.clip(rebuilt, 0, 255).astype(np.uint8)


def apply_effect(rgba: np.ndarray, repeat_count: int) -> np.ndarray:
    current_rgb = rgba[..., :3]
    alpha = rgba[..., 3:4]
    for _ in range(repeat_count):
        current_rgb = degrade_once(current_rgb)
    return np.concatenate((current_rgb, alpha), axis=-1)


def resolve_output_path(input_path: Path, level: str, explicit_output: Optional[Path]) -> Path:
    if explicit_output is not None:
        return explicit_output
    slug = LEVEL_PRESETS[level]["slug"]
    return input_path.parent / f"{input_path.stem}-e-patina-{slug}.png"


def main() -> None:
    args = parse_args()
    input_path = resolve_input_path(args.input)
    repeat_count = LEVEL_PRESETS[args.level]["times"]
    explicit_output = Path(args.output).expanduser().resolve() if args.output else None
    output_path = resolve_output_path(input_path, args.level, explicit_output)

    if output_path.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing file: {output_path}\n"
            "Pass --overwrite to replace it."
        )

    original_width, original_height = probe_size(input_path)
    working_width, working_height = scaled_size(
        original_width,
        original_height,
        DEFAULT_WORKING_SHORT_SIDE,
    )
    rgba = load_rgba_scaled(input_path, working_width, working_height)
    aged = apply_effect(rgba, repeat_count=repeat_count)
    save_rgba(
        output_path,
        aged,
        overwrite=args.overwrite,
        output_width=working_width * DEFAULT_OUTPUT_SCALE_FACTOR,
        output_height=working_height * DEFAULT_OUTPUT_SCALE_FACTOR,
    )
    print(
        f"aged {input_path} -> {output_path} "
        f"(level={args.level}, times={repeat_count}, floor_step={DEFAULT_FLOOR_STEP}, "
        f"short_side={DEFAULT_WORKING_SHORT_SIDE}, output_scale={DEFAULT_OUTPUT_SCALE_FACTOR}x)"
    )


if __name__ == "__main__":
    main()
