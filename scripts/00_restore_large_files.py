from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

TARGETS = [
    ROOT / "data/processed/operational_demo.sqlite3",
    ROOT / "_saved_versions/b2b_course_work_portable_20260608_161718.tar.gz",
]


def restore_from_parts(target: Path) -> None:
    parts = sorted(target.parent.glob(target.name + ".part-*"))
    if not parts:
        print(f"No split parts found for {target.relative_to(ROOT)}")
        return
    if target.exists():
        print(f"Already exists: {target.relative_to(ROOT)}")
        return
    with target.open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())
    print(f"Restored: {target.relative_to(ROOT)} from {len(parts)} parts")


def main() -> None:
    for target in TARGETS:
        restore_from_parts(target)


if __name__ == "__main__":
    main()

