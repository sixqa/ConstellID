"""Build sample-level family metadata for the manuscript family HDF5 cohort."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py


def family_members(root: Path) -> dict[str, str]:
    members: dict[str, str] = {}
    for family_dir in sorted(root.glob("fam*")):
        if not family_dir.is_dir():
            continue
        for identity_dir in family_dir.iterdir():
            if not identity_dir.is_dir():
                continue
            identity = identity_dir.name
            if identity in members:
                raise ValueError(f"identity {identity} occurs in multiple families")
            members[identity] = family_dir.name
    if not members:
        raise ValueError(f"no fam*/identity directories found under {root}")
    return members


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=Path, required=True)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    members = family_members(args.families)
    rows = []
    missing = set(members)
    with h5py.File(args.hdf5, "r") as handle:
        for class_name in sorted(handle.keys()):
            family = members.get(class_name)
            if family is None:
                continue
            missing.discard(class_name)
            for sample_name in handle[class_name].keys():
                rows.append(
                    {
                        "class": class_name,
                        "sample": sample_name,
                        "family": family,
                    }
                )
    if missing:
        raise ValueError(
            f"{len(missing)} family identities are absent from {args.hdf5}: "
            f"{sorted(missing)[:5]}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("class", "sample", "family"))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"saved {len(rows)} samples from {len(members)} identities "
        f"and {len(set(members.values()))} families to {args.output}"
    )


if __name__ == "__main__":
    main()
