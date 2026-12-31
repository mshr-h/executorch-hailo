# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Build both packages and a complete source ZIP from one reviewed snapshot."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import runtime_wheel
from check_release import ROOT, check, check_source, inspect


def build(output, *, preview=False, runtime_sdk=None):
    output = output.resolve()
    check(not output.is_relative_to(ROOT), "Choose an output directory outside the source tree")
    check(not output.exists() or not any(output.iterdir()), "Use an empty output directory")
    files = check_source(preview=preview)
    with tempfile.TemporaryDirectory(prefix="et-hailo-") as temp:
        source = Path(temp) / "source"
        dist = Path(temp) / "dist"
        dist.mkdir()
        # Build from the same bytes that go into the ZIP, excluding ignored local files.
        with zipfile.ZipFile(dist / "source.zip", "w") as archive:
            for name, data in files.items():
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                mode = 0o755 if (ROOT / name).stat().st_mode & 0o111 else 0o644
                path.chmod(mode)
                entry = zipfile.ZipInfo(f"source/{name}")
                entry.external_attr = (0o100000 | mode) << 16
                archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)

        for package in (source, source / "compilers/dfc"):
            subprocess.run(
                [
                    "uv",
                    "build",
                    "--python",
                    "3.12",
                    "--no-create-gitignore",
                    "--out-dir",
                    dist,
                    package,
                ],
                cwd=temp,
                check=True,
            )
        if runtime_sdk:
            runtime_wheel.build(source, dist, runtime_sdk)
        artifacts = sorted(dist.iterdir())
        check(len(artifacts) == (6 if runtime_sdk else 5), "Unexpected artifact count")
        hashes = []
        for path in artifacts:
            inspect(path, files)
            hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
        (dist / "SHA256SUMS").write_text("".join(hashes))
        shutil.copytree(dist, output, dirs_exist_ok=True)
    print(f"{'Preview' if preview else 'Release candidate'} saved in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Empty destination outside the repository")
    parser.add_argument("--preview", action="store_true", help="Include uncommitted source changes")
    parser.add_argument(
        "--runtime-sdk",
        type=Path,
        help="Also build the native wheel with this ExecuTorch SDK prefix on a Pi",
    )
    args = parser.parse_args()
    try:
        build(args.output, preview=args.preview, runtime_sdk=args.runtime_sdk)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from None
