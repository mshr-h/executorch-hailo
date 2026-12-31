# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Check SDK, lock and CI pins without importing the SDK or running a resolver."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPU = {"executorch", "torch", "torchao", "torchvision"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_lock(path):
    pins = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([a-z0-9-]+)==([0-9]+(?:\.[0-9]+)*(?:\+cpu)?)", line)
        require(match, f"{path.name}: expected an exact stable pin, got {line!r}")
        name, version = match.groups()
        require(name not in pins, f"{path.name}: duplicate {name}")
        pins[name] = version
    require(pins, f"{path.name}: empty lock")
    return pins


def check_dependencies(root=ROOT):
    tools = root / "tools"
    dfc = root / "compilers/dfc"
    core = tomllib.loads((root / "pyproject.toml").read_text())
    adapter = tomllib.loads((dfc / "pyproject.toml").read_text())
    py = core["project"]
    require(core["build-system"] == adapter["build-system"], "Build backends differ")
    require(py["requires-python"] == adapter["project"]["requires-python"], "Python ranges differ")
    uv = core["tool"]["uv"]
    require(
        uv["index"]
        == [
            {"name": "pytorch-cpu", "url": "https://download.pytorch.org/whl/cpu", "explicit": True}
        ]
        and uv["sources"] == {name: {"index": "pytorch-cpu"} for name in CPU},
        "Expected explicit PyTorch CPU sources",
    )
    pi, aot = (read_lock(tools / name) for name in ("pi.lock", "aot.lock"))
    common = py["dependencies"]
    export = py["optional-dependencies"]["aot"] + core["dependency-groups"]["vision"]
    for pins, requirements in ((pi, common), (aot, common + export)):
        for spec in requirements:
            name, sep, version = spec.partition("==")
            if sep:
                require(pins.get(name) == version, f"Lock out of sync with {spec}")
        for name in CPU & pins.keys():
            require(pins[name].endswith("+cpu"), f"Expected CPU build of {name}")
    require("torchvision" not in pi and "cmake" in pi, "Incorrect Pi lock")
    sdk = pi["executorch"]
    cmake = (root / "CMakeLists.txt").read_text()
    require(
        f'EXECUTORCH_BUILD_VERSION STREQUAL "{sdk}"' in cmake
        and f"find_package(executorch {sdk.split('+')[0]} EXACT CONFIG REQUIRED)" in cmake,
        "ExecuTorch version mismatch in CMake",
    )

    # These files must agree even on CI hosts without the target SDK or DFC.
    core_src = root / "src/executorch_hailo"
    runtime = (core_src / "runtime.py").read_text()
    (abi,) = re.findall(r"(?m)^ABI = (\d+)$", runtime)
    (hailort,) = re.findall(r'(?m)^HAILORT = "([0-9.]+)"$', runtime)
    header = (root / "include/executorch_hailo/delegate.h").read_text()
    require(f"#define ET_HAILO_ABI_VERSION {abi}" in header.splitlines(), "C ABI mismatch")
    require(
        f"find_package(HailoRT {hailort} EXACT CONFIG REQUIRED)" in cmake,
        "HailoRT version mismatch",
    )
    (protocol,) = re.findall(
        r"(?m)^PROTOCOL_VERSION = (\d+)$", (core_src / "_protocol.py").read_text()
    )
    worker = (dfc / "src/executorch_hailo_dfc/worker.py").read_text()
    require(f"PROTOCOL = {protocol}" in worker.splitlines(), "Compiler protocol mismatch")

    compiler = read_lock(dfc / "requirements.lock")
    require("hailo-dataflow-compiler" not in compiler, "Supply the SDK wheel separately")
    for requirement in adapter["project"]["dependencies"]:
        package, version = requirement.split("==")
        require(
            compiler.get(package.split("[")[0]) == version, f"DFC lock differs from {requirement}"
        )

    workflow = (root / ".github/workflows/checks.yml").read_text()
    (builder,) = core["build-system"]["requires"]
    version = builder.removeprefix("uv_build==")
    versions = re.findall(r'(?m)^ +version: "([^"]+)"', workflow)
    require(set(versions) == {version}, "CI uv and build backend versions differ")
    for tool in ("ruff", "reuse"):
        pins = re.findall(rf"uvx {tool}==([\d.]+)", workflow)
        require(len(set(pins)) == 1, f"Missing or inconsistent CI pin for {tool}")
    for package in ("numpy", "onnx"):
        require(
            f"--with {package}=={compiler[package]} " in workflow, f"CI adapter {package} mismatch"
        )


if __name__ == "__main__":
    try:
        check_dependencies()
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
    print("Dependency pins agree")
