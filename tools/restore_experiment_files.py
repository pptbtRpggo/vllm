# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify and restore an experiment manifest from a worker-receipts checkout."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


def restore(manifest, dest):
    root = manifest.resolve().parent.parent
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    data = json.loads(manifest.read_text("utf-8"))
    if data["format"] != 1:
        raise ValueError("Unsupported receipt format")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        pending = []
        for key, item in data["files"].items():
            if (
                not key.startswith(("results/", "data/"))
                or "\\" in key
                or ".." in key.split("/")
            ):
                raise ValueError("Unsafe output name")
            output = dest / Path(key).name
            if (
                output.exists()
                or output.is_symlink()
                or not output.resolve().is_relative_to(dest)
            ):
                raise FileExistsError(output)
            stage = Path(tmp) / output.name
            digest = hashlib.sha256()
            with stage.open("xb") as stream:
                for part in item["parts"]:
                    source = (root / part).resolve()
                    if not source.is_relative_to(root) or (
                        part != key and not part.startswith(key + ".parts/")
                    ):
                        raise ValueError("Unsafe part")
                    with source.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(chunk)
                            stream.write(chunk)
            if (
                stage.stat().st_size != item["size"]
                or digest.hexdigest() != item["sha256"]
            ):
                raise ValueError(f"Verification failed for {key}")
            pending.append((stage, output))
        for stage, output in pending:
            with stage.open("rb") as source, output.open("xb") as target:
                shutil.copyfileobj(source, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    restore(args.manifest, args.output)
    print("Verified and restored", args.manifest.name)
