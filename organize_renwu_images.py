from __future__ import annotations

from pathlib import Path
import argparse
import re
import shutil

from PIL import Image


ROOT = Path(r"E:\xinde\renwu")
CATEGORY_FOLDERS = {
    ("女", "原图"): ROOT / "女原图",
    ("男", "原图"): ROOT / "男原图",
    ("女", "遮挡图"): ROOT / "女遮挡图",
    ("男", "遮挡图"): ROOT / "男遮挡图",
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def normalize_gender(text: str) -> str:
    if any(token in text for token in ("男", "male", "man", "boy")):
        return "男"
    return "女"


def classify_image(path: Path) -> tuple[str, str]:
    text = f"{path.name} {path.parent.name} {path.parent.parent.name if path.parent.parent else ''}"
    gender = normalize_gender(text)
    stem = path.stem.lower()

    if stem.endswith("_base") or "原图" in stem:
        return gender, "原图"

    if any(token in stem for token in ("遮挡", "mask", "censor", "参考")):
        return gender, "遮挡图"

    try:
        with Image.open(path) as img:
            width, height = img.size
    except Exception:
        return gender, "原图"

    if width >= height * 1.15:
        return gender, "遮挡图"
    return gender, "原图"


def target_name(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"(_base|-response|_response)$", "", stem)
    stem = stem.replace("_遮挡参考", "")
    return stem + path.suffix


def unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest

    for idx in range(2, 1000):
        candidate = dest.with_name(f"{dest.stem}_{idx}{dest.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"unable to find unique name for {dest}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Organize renwu images into 4 category folders.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned moves only.")
    args = parser.parse_args()

    for folder in CATEGORY_FOLDERS.values():
        folder.mkdir(parents=True, exist_ok=True)

    moves: list[tuple[Path, Path]] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTS and path.suffix.lower() != ".json":
            continue
        if any(part in CATEGORY_FOLDERS.values() for part in path.parents):
            continue

        if path.suffix.lower() == ".json":
            if "response" not in path.stem.lower():
                continue
            gender = normalize_gender(f"{path.name} {path.parent.name}")
            dest = CATEGORY_FOLDERS[(gender, "原图")] / target_name(path)
        else:
            gender, kind = classify_image(path)
            dest = CATEGORY_FOLDERS[(gender, kind)] / target_name(path)

        dest = unique_dest(dest)
        moves.append((path, dest))

    for source, dest in moves:
        print(f"{source} -> {dest}")
        if not args.dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(dest))

    if not args.dry_run:
        # Remove empty directories left behind by the old loose layout.
        for path in sorted((p for p in ROOT.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            if path in CATEGORY_FOLDERS.values():
                continue
            try:
                next(path.iterdir())
            except StopIteration:
                path.rmdir()

        print(f"moved {len(moves)} files")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
