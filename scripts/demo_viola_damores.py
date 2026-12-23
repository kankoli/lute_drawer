#!/usr/bin/env python3
"""Render SVG previews for viola d’amore construction classes."""
import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bowed_strings.viola_damore import (BohemianViolaDAmore, GoldenCornerViolaDAmore,
                                        GoldenWidthViolaDAmore)
from bowed_strings.viola_damore.choices import ReturnRadii, WaistStation, WaistWidth


class BohemianWideWaist(BohemianViolaDAmore):
    waist_station = WaistStation(21 / 10, "m")
    waist_width = WaistWidth(13 / 10, "M")
    return_radii = ReturnRadii(1 / 4, "m", 1 / 3, "M")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--construction", action="store_true",
                        help="include full compass circles and centre lines")
    args = parser.parse_args()
    variants = (BohemianViolaDAmore, BohemianWideWaist, GoldenWidthViolaDAmore,
                GoldenCornerViolaDAmore)
    output = PROJECT_ROOT / "output_svg" / "viola_damore"
    output.mkdir(exist_ok=True)
    for cls in variants:
        outline = cls().build()
        path = output / f"{cls.__name__}.svg"
        outline.save(path, construction=args.construction)
        print(f"Rendered {cls.__name__} -> {path}")


if __name__ == "__main__":
    main()
