#!/usr/bin/env python3
"""Validate local manuscript assets and build the current Overleaf ZIP."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(__file__).resolve().parent / "ai4biosig2026"


def package_files() -> list[Path]:
    main = PROJECT / "main.tex"
    source = main.read_text(encoding="utf-8")
    figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", source)
    files = [main, PROJECT / "README.md"]
    for name in figures:
        candidates = [PROJECT / name, PROJECT / "figures" / name]
        match = next((p for p in candidates if p.is_file()), None)
        if match is None:
            raise FileNotFoundError(f"Missing manuscript figure: {name}")
        if not match.resolve().is_relative_to(PROJECT.resolve()):
            raise ValueError(f"Figure is outside the portable project: {name}")
        files.append(match)
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    return sorted(set(files))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check paths without writing a ZIP")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "output/submission/ai4biosig2026-overleaf.zip")
    args = parser.parse_args()
    files = package_files()
    if args.check:
        print(f"All {len(files)} package files exist; figure paths resolve inside {PROJECT}.")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            # Fixed timestamps avoid changing the archive when sources are unchanged.
            info = zipfile.ZipInfo(path.relative_to(PROJECT).as_posix())
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    print(f"Wrote {args.output} ({len(files)} files). Compile main.tex before submitting.")


if __name__ == "__main__":
    main()
