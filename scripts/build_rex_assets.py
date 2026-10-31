"""Derive the small Rex pose images that ``regrex.plotting`` packages from the full-size artwork.

The full-size drawings are documentation assets (``docs/assets/rex-<pose>.png``, kept beside the
logo). This script crops each one to its drawn pixels, scales it to a fixed height and quantises it to
a small palette so the package carries ~13 KB per pose. Run it after adding or redrawing a pose:

    uv run python scripts/build_rex_assets.py --source-dir docs/assets --output-dir regrex/plotting/assets

Pose names follow ``regrex.plotting.illustrated.REX_POSES``; the source file for ``held_out`` is
``rex-held-out.png`` and the packaged file is ``rex_held_out.png``. The ``guitar`` pose is the logo
itself (``regrex-logo.png``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from regrex.plotting.illustrated import REX_POSES
from regrex.utils.logger import setup_logger

logger = setup_logger("build_rex_assets")

HEIGHT = 320  # pixels; about 1.3 in at the 250 dpi the gallery and docs render at
ALPHA_CUTOFF = 40  # alpha below this counts as background when cropping
HALO_CUTOFF = 64  # alpha below this is dropped after resampling so no faint halo sits on the paper
PAD_FRACTION = 0.02
PALETTE_SIZE = 48
LOGO_POSE = "guitar"
LOGO_FILE = "regrex-logo.png"


def build_pose(source: Path, target: Path) -> None:
    """Crop, scale and quantise one pose drawing."""
    image = Image.open(source).convert("RGBA")
    box = image.getchannel("A").point(lambda a: 255 if a > ALPHA_CUTOFF else 0).getbbox()
    if box is None:
        msg = f"{source} has no opaque pixels"
        logger.error(msg)
        raise ValueError(msg)
    pad = int(PAD_FRACTION * image.height)
    x0, y0, x1, y1 = box
    image = image.crop((max(0, x0 - pad), max(0, y0 - pad), min(image.width, x1 + pad), min(image.height, y1 + pad)))
    image = image.resize((round(image.width * HEIGHT / image.height), HEIGHT), Image.Resampling.LANCZOS)
    red, green, blue, alpha = image.split()
    alpha = alpha.point(lambda a: 0 if a < HALO_CUTOFF else 255)
    quantised = Image.merge("RGBA", (red, green, blue, alpha)).quantize(
        colors=PALETTE_SIZE, method=Image.Quantize.FASTOCTREE
    )
    quantised.save(target, optimize=True)
    logger.info("%s -> %s (%dx%d, %.1f KB)", source.name, target.name, *quantised.size, target.stat().st_size / 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=Path, required=True, help="directory holding rex-<pose>.png drawings")
    parser.add_argument("--output-dir", type=Path, required=True, help="regrex/plotting/assets or a scratch directory")
    parser.add_argument("--poses", nargs="+", default=list(REX_POSES), help="poses to build (default: all)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    missing = [pose for pose in args.poses if pose not in REX_POSES]
    if missing:
        msg = f"Unknown poses {missing}; choose from {', '.join(REX_POSES)}"
        logger.error(msg)
        raise SystemExit(msg)
    for pose in args.poses:
        source = args.source_dir / (LOGO_FILE if pose == LOGO_POSE else f"rex-{pose.replace('_', '-')}.png")
        if not source.is_file():
            msg = f"Missing source drawing {source}"
            logger.error(msg)
            raise SystemExit(msg)
        build_pose(source, args.output_dir / f"rex_{pose}.png")


if __name__ == "__main__":
    main()
