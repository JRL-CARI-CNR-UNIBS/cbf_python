"""Generate Printable Sharework Station Markers (P1-P6 PNGs + A4 PDF).

What this script does
---------------------
Generates physical print-ready square markers (`P1`-`P6`) matching the exact
colors, white border, and bold white numerals rendered in Meshcat, plus a
combined 6-page A4 PDF (`stations_print_A4.pdf`) scaled to `16 cm x 16 cm` at
300 DPI for taping onto the Sharework workbench (`rail_0` / `table_0`).

How to use it
-------------
Run from the repository root with your Python virtualenv activated:

    cd <path/to/cbf_python>
    source <path/to/venv>/bin/activate

    # Generate markers into assets/station_markers/ (default 16 cm at 300 DPI)
    python -m cbf_python.scripts.generate_station_markers

    # Optional custom size or output folder
    python -m cbf_python.scripts.generate_station_markers --size-cm 14 --output-dir assets/station_markers
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cbf_python.utils.config_loader import load_yaml
from cbf_python.utils.operator_display import DEFAULT_STATION_NAMES, generate_printable_station_markers


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Generate print-ready P1-P6 station markers for the Sharework cell.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "assets" / "station_markers",
        help="Destination directory for PNGs and stations_print_A4.pdf.",
    )
    parser.add_argument(
        "--config",
        default="hri_validation_program.yaml",
        help="YAML config filename in config/ listing station names.",
    )
    parser.add_argument(
        "--size-cm",
        type=float,
        default=16.0,
        help="Physical printed square side length in centimeters (default: 16.0 cm).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Print resolution in DPI (default: 300).",
    )
    args = parser.parse_args()

    try:
        prog_cfg = load_yaml(args.config)
        station_names = tuple(sorted(prog_cfg.get("stations", {}).keys())) or DEFAULT_STATION_NAMES
    except Exception:
        station_names = DEFAULT_STATION_NAMES

    written = generate_printable_station_markers(
        output_dir=args.output_dir,
        station_names=station_names,
        size_cm=args.size_cm,
        dpi=args.dpi,
    )
    print(f"Generated {len(written)} printable station files in {args.output_dir}:")
    for p in written:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
