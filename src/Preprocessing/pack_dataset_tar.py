"""Pack BOSSbase Cover/Stego image folders into flat uncompressed .tar archives.

Archives are written under `<dataset_root>/_tar/` with names matching the Colab
fast-sync helper in `src/Exp/*.ipynb`:
- `Cover_<variant>.tar` (e.g. `Cover_256x256.tar`)
- `Stego_<variant>_<algo>-<bpp>_bpp.tar` (e.g. `Stego_256x256_S-UNIWARD-0.4_bpp.tar`)

Each `.tar` stores flat filenames (`1.pgm`, `2.pgm`, ...) with no nested folders
and skips `desktop.ini`, so `tar -xf <archive>.tar -C <dst_dir>` streams directly
into the target folder in seconds on Google Colab.
"""

from __future__ import annotations

import argparse
import os
import tarfile
import time
from pathlib import Path


def _discover_targets(dataset_root: Path, variant: str, only: str) -> list[tuple[Path, Path]]:
    tar_dir = dataset_root / "_tar"
    targets: list[tuple[Path, Path]] = []

    if only in ("all", "cover"):
        cover_dir = dataset_root / "Cover" / variant
        if cover_dir.is_dir():
            targets.append((cover_dir, tar_dir / f"Cover_{variant}.tar"))

    if only in ("all", "stego"):
        stego_root = dataset_root / "Stego" / variant
        if stego_root.is_dir():
            subdirs = sorted(
                (p for p in stego_root.iterdir() if p.is_dir() and not p.name.startswith("_")),
                key=lambda p: p.name,
            )
            for subdir in subdirs:
                tar_name = f"Stego_{variant}_{subdir.name.replace(' ', '_')}.tar"
                targets.append((subdir, tar_dir / tar_name))

    return targets


def _pack_folder_flat(src_dir: Path, tar_path: Path, overwrite: bool = False, dry_run: bool = False) -> bool:
    with os.scandir(src_dir) as it:
        names = sorted(e.name for e in it if e.is_file() and e.name.lower() != "desktop.ini")

    if not names:
        print(f"[SKIP] Kosong: {src_dir}")
        return False

    if tar_path.is_file() and not overwrite:
        print(f"[SKIP] Sudah ada: {tar_path} ({len(names)} file sumber)")
        return False

    if dry_run:
        print(f"[DRY-RUN] {src_dir} ({len(names)} file) -> {tar_path}")
        return True

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = tar_path.with_name(tar_path.name + ".tmp")
    t0 = time.time()
    src_s = os.fspath(src_dir)
    try:
        with tarfile.open(tmp_path, "w:") as tf:
            for name in names:
                tf.add(os.path.join(src_s, name), arcname=name, recursive=False)
        os.replace(tmp_path, tar_path)
        size_mb = tar_path.stat().st_size / (1024 ** 2)
        print(f"[OK] {tar_path.name} ({len(names)} file, {size_mb:.1f} MB) selesai dalam {time.time() - t0:.1f}s")
        return True
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def main() -> int:
    repo_default = Path(__file__).resolve().parents[2] / "Dataset"
    parser = argparse.ArgumentParser(description="Pack Cover/Stego dataset folders into flat uncompressed .tar files.")
    parser.add_argument("--dataset-root", type=Path, default=repo_default, help="Path ke folder Dataset/ repository.")
    parser.add_argument("--variant", type=str, default="256x256", help="Varian ukuran dataset (default: 256x256).")
    parser.add_argument("--only", choices=("all", "cover", "stego"), default="all", help="Filter folder yang dipack.")
    parser.add_argument("--overwrite", action="store_true", help="Timpa file .tar yang sudah ada.")
    parser.add_argument("--dry-run", action="store_true", help="Tampilkan rencana tanpa membuat file .tar.")
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root tidak ditemukan: {dataset_root}")

    targets = _discover_targets(dataset_root, args.variant, args.only)
    if not targets:
        print(f"Tidak ada folder Cover/Stego untuk varian '{args.variant}' di {dataset_root}")
        return 1

    created = 0
    for src_dir, tar_path in targets:
        if _pack_folder_flat(src_dir, tar_path, overwrite=args.overwrite, dry_run=args.dry_run):
            created += 1

    print(f"Selesai. Target diproses: {len(targets)}, arsip dibuat/rencana: {created}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
