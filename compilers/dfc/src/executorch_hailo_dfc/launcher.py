# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Configure the DFC process before the dynamic loader starts Python."""

import argparse
import os
import pwd
import sys
import sysconfig
from pathlib import Path


def worker_environment(site_packages):
    nvidia = site_packages / "nvidia"
    cuda = nvidia / "cuda_nvcc"
    libraries = sorted(nvidia.glob("*/lib"))
    if not libraries or not (cuda / "bin" / "ptxas").is_file():
        raise RuntimeError("Missing CUDA 12 packages in the DFC environment. Run bootstrap.sh.")
    keep = ("HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    # Provide the standard login identity even in a clean subprocess.
    account = pwd.getpwuid(os.getuid())
    env.setdefault("HOME", account.pw_dir)
    env.update(
        USER=account.pw_name,
        PATH=os.pathsep.join((str(cuda / "bin"), str(Path(sys.executable).parent), os.defpath)),
        LD_LIBRARY_PATH=os.pathsep.join(map(str, libraries)),
        PYTHONNOUSERSITE="1",
    )
    return env


def main():
    cli = argparse.ArgumentParser(description="Compile an ExecuTorch Hailo ONNX request")
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Check SDK and GPU, print JSON")
    modes.add_argument("request", type=Path, nargs="?")
    args = cli.parse_args()
    try:
        env = worker_environment(Path(sysconfig.get_path("purelib")))
    except RuntimeError as error:
        cli.error(str(error))
    argument = "--check" if args.check else str(args.request.absolute())
    os.execve(
        sys.executable,
        [sys.executable, "-I", "-u", "-m", "executorch_hailo_dfc.worker", argument],
        env,
    )
