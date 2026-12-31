# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Local packaging checks, independent of the SDK and device."""

import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

import runtime_wheel
from check_release import check_links, check_pure_wheel, check_record, check_scripts, read_archive


class DistributionTests(unittest.TestCase):
    def test_wheel_scripts(self):
        scripts = {"tool": "package:main"}
        header = b"[console_scripts]\n"
        check_scripts(header + b"tool = package:main\n", scripts)
        for entry in (b"", b"tool = package:other", b"Tool = package:main", b"tool", b"[other]"):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, "entry points"):
                check_scripts(header + entry, scripts)

    def test_native_wheel_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / runtime_wheel.filename("0.1.0")
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr(zipfile.ZipInfo("delegate.so"), b"\x00binary")
            with self.assertRaisesRegex(ValueError, "Binary"):
                read_archive(wheel)
            with self.assertRaisesRegex(ValueError, "AArch64"):
                read_archive(wheel, native_library="delegate.so")

    def test_pure_wheel(self):
        data = b"Root-Is-Purelib: true\nTag: py3-none-any\n"
        check_pure_wheel(data)
        for bad in (
            data.replace(b"any", b"linux_aarch64"),
            data.replace(b"true", b"false"),
            data * 2,
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_pure_wheel(bad)

    def test_included_links(self):
        docs = {"docs/guide.md": b"[Read](../README.md#start)", "README.md": b"[Start](#start)"}
        check_links(docs)
        del docs["README.md"]
        with self.assertRaisesRegex(ValueError, "Broken local link"):
            check_links(docs)

    def test_sdist_headers(self):
        for attribute, value in (
            ("uname", "builder"),
            ("gname", "staff"),
            ("uid", 1),
            ("gid", 2),
            ("mtime", 3),
            ("pax_headers", {"atime": "4"}),
        ):
            with self.subTest(attribute=attribute), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "package.tar.gz"
                with tarfile.open(path, "w:gz") as archive:
                    member = tarfile.TarInfo("package/file")
                    setattr(member, attribute, value)
                    archive.addfile(member, io.BytesIO(b""))
                with self.assertRaisesRegex(ValueError, "metadata"):
                    read_archive(path)

    def test_wheel_record(self):
        line = b"file,sha256=47DEQpj8HBSa-_TImW-5JCeuQeRkm5NMpJWZG3hSuFU,0\n"
        record = b"RECORD,,\n"
        files = {"file": b""}
        files["RECORD"] = runtime_wheel.record(files, "RECORD")
        self.assertEqual(files["RECORD"], line + record)
        check_record(files, "RECORD")
        for bad in (record, line * 2 + record, line.replace(b",0", b",1") + record):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_record({**files, "RECORD": bad}, "RECORD")
        with self.assertRaises(ValueError):
            check_record({**files, "file": b"changed"}, "RECORD")


if __name__ == "__main__":
    unittest.main()
