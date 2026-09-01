#!/usr/bin/env python3
"""Fetch baseline repositories used by the CIGMA experiments."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="Baseline names; omit to fetch all registered baselines")
    ap.add_argument("--registry", default="baselines/registry.yaml")
    args = ap.parse_args()

    data = yaml.safe_load(Path(args.registry).read_text())["baselines"]
    names = args.names or list(data)
    unknown = [n for n in names if n not in data]
    if unknown:
        raise SystemExit(f"Unknown baseline(s): {', '.join(unknown)}")

    for name in names:
        entry = data[name]
        dest = Path(entry["directory"])
        if dest.exists():
            print(f"{name}: {dest} already exists")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {name} -> {dest}")
        subprocess.run(["git", "clone", "--depth", "1", entry["repository"], str(dest)], check=True)


if __name__ == "__main__":
    main()
