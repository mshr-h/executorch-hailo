# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Regression tests for updates made from a full checkout."""

import shutil
import tempfile
import unittest
from pathlib import Path

from check_dependencies import ROOT, check_dependencies, read_lock


class DependencyTests(unittest.TestCase):
    def test_lock_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pins"
            for text in (
                "torch>=2",
                "torch==2.0rc1",
                "torch @ file:///tmp/test",
                "torch==2.0\ntorch==2.0",
                "",
            ):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    path.write_text(text)
                    read_lock(path)

    def test_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (
                ".github/workflows/checks.yml",
                "CMakeLists.txt",
                "pyproject.toml",
                "include/executorch_hailo/delegate.h",
                "src/executorch_hailo/runtime.py",
                "src/executorch_hailo/_protocol.py",
                "compilers/dfc/src/executorch_hailo_dfc/worker.py",
                "tools/pi.lock",
                "tools/aot.lock",
                "compilers/dfc/pyproject.toml",
                "compilers/dfc/requirements.lock",
            ):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, root / name)
            check_dependencies(root)
            for name, pattern, reason in (
                ("CMakeLists.txt", "EXECUTORCH_BUILD_VERSION", "ExecuTorch version"),
                ("include/executorch_hailo/delegate.h", "ET_HAILO_ABI_VERSION", "C ABI"),
                (
                    "compilers/dfc/src/executorch_hailo_dfc/worker.py",
                    "PROTOCOL =",
                    "Compiler protocol",
                ),
                ("CMakeLists.txt", "find_package(HailoRT", "HailoRT version"),
                ("tools/pi.lock", "torch", "Lock out of sync with torch=="),
                ("tools/aot.lock", "torchvision", "Lock out of sync with torchvision=="),
                (
                    "compilers/dfc/requirements.lock",
                    "tensorflow",
                    "DFC lock differs from tensorflow",
                ),
                (".github/workflows/checks.yml", "version", "CI uv"),
                ("compilers/dfc/requirements.lock", "onnx", "CI adapter onnx"),
                ("pyproject.toml", "explicit", "explicit PyTorch CPU"),
            ):
                with self.subTest(name=name, pattern=pattern):
                    path = root / name
                    data = path.read_text()
                    if path.suffix == ".lock":
                        before = read_lock(path)[pattern]
                        after = "0.0.1+cpu" if before.endswith("+cpu") else "0.0.1"
                        path.write_text(
                            data.replace(f"\n{pattern}=={before}\n", f"\n{pattern}=={after}\n")
                        )
                    else:
                        path.write_text(data.replace(pattern, "other"))
                    with self.assertRaisesRegex(ValueError, reason):
                        check_dependencies(root)
                    path.write_text(data)
