from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from nuclear_sfp_nn.serpent_data import download_serpent_archive, preprocess_serpent_archive, sha256_file


ZENODO_FILES = {
    "SKB2006.txt": "https://zenodo.org/api/records/11093087/files/SKB2006.txt/content",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify public source data for the ANE benchmark.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/source"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive = download_serpent_archive(args.output_dir / "UU_PWR_UOX-MOX.zip")
    for filename, url in ZENODO_FILES.items():
        path = args.output_dir / filename
        if not path.exists():
            urllib.request.urlretrieve(url, path)
    grid = args.output_dir / "serpent_uox_decay_grid.npz"
    if not grid.exists():
        preprocess_serpent_archive(archive, grid)
    manifest = {
        "serpent_archive": {"path": archive.name, "sha256": sha256_file(archive)},
        "processed_grid": {"path": grid.name, "sha256": sha256_file(grid)},
        "zenodo_files": {
            filename: {"url": url, "sha256": sha256_file(args.output_dir / filename)}
            for filename, url in ZENODO_FILES.items()
        },
    }
    (args.output_dir / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
