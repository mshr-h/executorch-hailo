# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Build the optional Linux runtime wheel from the reviewed source snapshot."""

import base64
import csv
import hashlib
import io
import os
import platform
import re
import subprocess
import tempfile
import tomllib
import zipfile

NAME = "executorch-hailo-runtime"
TAG = "py3-none-linux_aarch64"
LIB = "lib/libexecutorch_hailo.so"
HEADER = "include/executorch_hailo/delegate.h"
CMAKE = "lib/cmake/ExecuTorchHailo/ExecuTorchHailo"
CONFIGS = {CMAKE + part + ".cmake" for part in ("Config", "ConfigVersion")}
SDK_MODULE = "cmake/ExecuTorchHailoSDK.cmake"
SYMBOLS = {
    "et_hailo_register",
    "et_hailo_profile_begin",
    "et_hailo_profile_end",
    "et_hailo_abi_version",
    "et_hailo_version",
    "et_hailo_sdk_version",
    "et_hailo_hailort_version",
}


def package(version):
    return f"{NAME.replace('-', '_')}-{version}"


def filename(version):
    return f"{package(version)}-{TAG}.whl"


def metadata(project):
    version = project["version"]
    sdk = next(spec for spec in project["dependencies"] if spec.startswith("executorch=="))
    return {
        "METADATA": (
            f"Metadata-Version: 2.4\nName: {NAME}\nVersion: {version}\n"
            "Summary: Native Hailo-8L delegate for ExecuTorch on Linux aarch64\n"
            "License-Expression: MIT\nLicense-File: LICENSE\nLicense-File: THIRD_PARTY.md\n"
            f"Requires-Python: {project['requires-python']}\nRequires-Dist: {sdk}\n\n"
            "Requires external HailoRT 4.24.0, OpenSSL 3 and the shared ExecuTorch CPU SDK.\n"
        ).encode(),
        "WHEEL": (
            f"Wheel-Version: 1.0\nGenerator: executorch-hailo\nRoot-Is-Purelib: false\nTag: {TAG}\n"
        ).encode(),
    }


def verify_elf(data):
    """Read ELF metadata without loading or executing the candidate."""
    if data[:6] != b"\x7fELF\x02\x01" or data[16:20] != b"\x03\x00\xb7\x00":
        raise ValueError("Expected a little-endian ELF64 AArch64 shared library")
    if any(s in data for s in (b"/home/", b"/tmp/", b"/root/", b"/Users/")):
        raise ValueError("Unexpected build path in delegate")
    with tempfile.NamedTemporaryFile() as file:
        file.write(data)
        file.flush()

        def read(*args):
            return subprocess.check_output(
                [*args, file.name], env={**os.environ, "LC_ALL": "C"}, text=True
            )

        dynamic = read("readelf", "-dW")
        exports = read("nm", "-D", "--defined-only", "--format=just-symbols")
    if set(exports.splitlines()) != SYMBOLS:
        raise ValueError("Unexpected delegate exports")
    if (
        "Library soname: [libexecutorch_hailo.so]" not in dynamic
        or "Library runpath: [$ORIGIN:$ORIGIN/python3.12/site-packages/executorch/lib]"
        not in dynamic
        or "(RPATH)" in dynamic
    ):
        raise ValueError("Unexpected delegate SONAME or search path")
    needed = set(re.findall(r"Shared library: \[([^]]+)\]", dynamic))
    required = {"libexecutorch.so", "libhailort.so.4.24.0", "libcrypto.so.3"}
    allowed = required | {
        "libexecutorch_threadpool.so",
        "libc.so.6",
        "libgcc_s.so.1",
        "libstdc++.so.6",
        "libm.so.6",
        "ld-linux-aarch64.so.1",
    }
    if not required <= needed <= allowed:
        raise ValueError(f"Unexpected native dependencies {sorted(needed)}")


def contents(project, source):
    pkg = package(project["version"])
    dist = pkg + ".dist-info/"
    payload = pkg + ".data/data/"
    files = {dist + key: value for key, value in metadata(project).items()}
    files[payload + HEADER] = source[HEADER]
    files[payload + CMAKE + "SDK.cmake"] = source[SDK_MODULE]
    for name in ("LICENSE", "THIRD_PARTY.md"):
        files[dist + "licenses/" + name] = source[name]
    return files


def record(files, name):
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    for key, data in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        writer.writerow([key, "sha256=" + digest, len(data)])
    writer.writerow([name, "", ""])
    return text.getvalue().encode()


def build(source, dist, sdk):
    if (platform.system(), platform.machine()) != ("Linux", "aarch64"):
        raise ValueError("Build the runtime on Linux aarch64")
    project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
    sdk = sdk.resolve(strict=True)
    if not (sdk / "lib/cmake/executorch/executorch-config.cmake").is_file():
        raise ValueError("Expected the root of the ExecuTorch CPU wheel SDK")
    build = source.parent / "native-build"
    prefix = source.parent / "native-prefix"
    subprocess.run(
        [
            "cmake",
            "-S",
            source,
            "-B",
            build,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-Dexecutorch_DIR={sdk / 'lib/cmake/executorch'}",
            "-DCMAKE_INSTALL_LIBDIR=lib",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            "-DBUILD_TESTING=ON",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", build, "--parallel", "2"], check=True)
    subprocess.run(["ctest", "--test-dir", build, "--output-on-failure"], check=True)
    subprocess.run(["cmake", "--install", build], check=True)
    pkg = package(project["version"])
    files = contents(
        project,
        {
            name: (source / name).read_bytes()
            for name in (HEADER, SDK_MODULE, "LICENSE", "THIRD_PARTY.md")
        },
    )
    for path in CONFIGS | {LIB}:
        file = prefix / path
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"Expected a regular file at {path}")
        files[pkg + ".data/data/" + path] = file.read_bytes()
    key = pkg + ".dist-info/RECORD"
    files[key] = record(files, key)
    with zipfile.ZipFile(dist / filename(project["version"]), "x") as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.external_attr = (0o100755 if name.endswith(".so") else 0o100644) << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
