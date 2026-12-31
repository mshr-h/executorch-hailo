# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Check the source allowlist, notices and contents of local release archives."""

import argparse
import base64
import configparser
import csv
import hashlib
import io
import posixpath
import re
import stat
import subprocess
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

import runtime_wheel

ROOT = Path(__file__).resolve().parents[1]
VENDOR = {
    "examples/classification/third_party/stb_image.h": "594c2fe35d49488b4382dbfaec8f98366defca819d916ac95becf3e75f4200b3",
    "examples/classification/third_party/LICENSE": "7169810d8b6cf25c9bc0d1067ecce30bbff74a1ccafdfe37ccbe1ee7849d5c36",
    "examples/whisper/third_party/pocketfft_hdronly.h": "2d5d08fabaefa3e55b837a6f7564f9e395f0308668b6c033a7c63f19ceac4574",
    "examples/whisper/third_party/LICENSE": "d0d4b65cf6c1fdce766e7cc3a4a3a5c50b62e2783c49f93e5129b614a8c85c54",
}
CORE = {
    ".clang-format",
    "CMakeLists.txt",
    "cmake/ExecuTorchHailoConfig.cmake.in",
    runtime_wheel.SDK_MODULE,
    "LICENSE",
    "LICENSES/MIT.txt",
    "SECURITY.md",
    "THIRD_PARTY.md",
    "docs/backend.md",
    "docs/package.md",
    "pyproject.toml",
    "tools/bootstrap.sh",
    "tools/pi.lock",
    "tools/aot.lock",
}
ADAPTER = "compilers/dfc/"
ADAPTER_FILES = {
    "LICENSE",
    "README.md",
    "bootstrap.sh",
    "pyproject.toml",
    "requirements.lock",
    "src/executorch_hailo_dfc/__init__.py",
    "src/executorch_hailo_dfc/launcher.py",
    "src/executorch_hailo_dfc/worker.py",
    "tests/smoke.py",
    "tests/test_dfc.py",
}
PRIVATE = re.compile(
    r"/(?:home|Users|root)/[\w.-]+/|[A-Za-z]:\\Users\\|-----BEGIN [\w ]*PRIVATE KEY-----"
    r"|(?:gh[pousr]_|github_pat_|hf_|AKIA)[A-Za-z0-9_]{16,}|https?://[^/\s]+:[^/\s]+@"
)
MAX_SIZE = 1024 * 1024


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare_paths(label, expected, actual):
    difference = set(expected) ^ set(actual)
    check(not difference, f"{label} has missing or unexpected paths: {sorted(difference)}")


def check_text(name, data):
    check(len(data) <= MAX_SIZE and b"\0" not in data, f"Binary or oversized file: {name}")
    check(not PRIVATE.search(data.decode("utf-8")), f"Review private content in {name}")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def check_links(files):
    """Resolve inline Markdown file links within the current distribution."""
    for name, data in files.items():
        if not name.endswith(".md"):
            continue
        for url in re.findall(r"\]\(([^)\s]+)\)", data.decode()):
            if url.startswith(("https://", "http://", "mailto:", "#")):
                continue
            path = posixpath.join(posixpath.dirname(name), url.split("#", 1)[0])
            check(posixpath.normpath(path) in files, f"Broken local link in {name}: {url}")


def reviewed_files(*, preview=False):
    if not preview:
        check(not git("status", "--porcelain"), "Use a clean commit or specify --preview")
    names = git("ls-files", "--cached", "--others", "--exclude-standard", "-z").decode()
    paths = {name for name in names.split("\0") if name}
    paths.difference_update(git("ls-files", "--deleted", "-z").decode().split("\0"))
    approved = [
        line
        for line in (ROOT / "tools/release-files.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    check(approved == sorted(set(approved)), "Sort the release allowlist and remove duplicates")
    compare_paths("Source tree", approved, paths)
    files = {}
    for path in approved:
        file = ROOT / path
        check(file.resolve() == file and file.is_file(), f"Expected a regular file: {path}")
        data = file.read_bytes()
        if not preview:
            check(data == git("cat-file", "blob", f"HEAD:{path}"), f"Changed source: {path}")
        check_text(path, data)
        files[path] = data
    check_links(files)
    for path, digest in VENDOR.items():
        check(hashlib.sha256(files[path]).hexdigest() == digest, f"Changed vendor file: {path}")
    check(files["LICENSE"] == files["LICENSES/MIT.txt"], "MIT notice mismatch")
    check(files[ADAPTER + "LICENSE"] == files["LICENSE"], "Adapter MIT notice mismatch")
    compare_paths(
        "DFC adapter",
        ADAPTER_FILES,
        {name.removeprefix(ADAPTER) for name in files if name.startswith(ADAPTER)},
    )
    check(
        files["LICENSES/BSD-3-Clause.txt"] == files["examples/whisper/third_party/LICENSE"],
        "PocketFFT notice mismatch",
    )
    for name in ("classification", "whisper"):
        check(f"examples/{name}/ASSETS.md" in files, f"Missing asset provenance for {name}")
    return files


def read_archive(path, *, native_library=None):
    files = {}

    def add(name, data):
        parts = PurePosixPath(name)
        check(
            not parts.is_absolute()
            and ".." not in parts.parts
            and str(parts) == name
            and "\\" not in name
            and name not in files,
            f"Unsafe or duplicate path: {name}",
        )
        if name == native_library:
            runtime_wheel.verify_elf(data)
        else:
            check_text(name, data)
        files[name] = data

    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            for entry in archive:
                check(
                    (entry.uid, entry.gid, entry.uname, entry.gname, entry.mtime)
                    == (0, 0, "", "", 0)
                    and set(entry.pax_headers) <= {"path", "size"},
                    f"Unexpected owner or metadata: {entry.name}",
                )
                if entry.isdir():
                    continue
                check(entry.isreg() and entry.size <= MAX_SIZE, f"Unexpected entry: {entry.name}")
                add(entry.name, archive.extractfile(entry).read())
    else:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if path.suffix == ".whl":
                    check(
                        info.date_time == (1980, 1, 1, 0, 0, 0) and not info.extra,
                        f"Unexpected wheel metadata: {info.filename}",
                    )
                check(
                    stat.S_IFMT(info.external_attr >> 16) in {0, stat.S_IFREG, stat.S_IFDIR}
                    and info.file_size <= MAX_SIZE,
                    f"Unexpected entry: {info.filename}",
                )
                if not info.is_dir():
                    add(info.filename, archive.read(info))
    if path.suffix != ".whl":
        roots = {name.split("/")[0] for name in files}
        check(len(roots) == 1 and all("/" in name for name in files), "Expected one archive root")
        return {name.split("/", 1)[1]: data for name, data in files.items()}
    return files


def check_record(files, record):
    rows = list(csv.reader(io.StringIO(files[record].decode())))
    check(all(len(row) == 3 for row in rows), "Invalid wheel RECORD row")
    compare_paths("Wheel RECORD", files, [row[0] for row in rows])
    check(len(rows) == len(files), "Duplicate wheel RECORD entry")
    for name, digest, size in rows:
        if name == record:
            check(not digest and not size, "Invalid wheel RECORD self-reference")
            continue
        data = files[name]
        sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        check((digest, size) == (f"sha256={sha}", str(len(data))), f"Invalid RECORD for {name}")


def check_scripts(data, scripts):
    entries = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    entries.optionxform = str
    try:
        entries.read_string(data.decode())
    except configparser.Error as error:
        raise ValueError("Invalid wheel entry points") from error
    check(
        entries.sections() == ["console_scripts"]
        and not entries.defaults()
        and dict(entries["console_scripts"]) == scripts,
        "Wheel entry points differ from project.scripts",
    )


def check_pure_wheel(data):
    fields = BytesParser().parsebytes(data)
    check(fields.get_all("Tag") == ["py3-none-any"], "Unexpected wheel Tag")
    check(fields.get_all("Root-Is-Purelib") == ["true"], "Expected Root-Is-Purelib: true")


def inspect_runtime(path, tracked, project):
    package = runtime_wheel.package(project["version"])
    payload = package + ".data/data/"
    record = package + ".dist-info/RECORD"
    library = payload + runtime_wheel.LIB
    files = read_archive(path, native_library=library)
    expected = runtime_wheel.contents(project, tracked)
    generated = {payload + c for c in runtime_wheel.CONFIGS}
    compare_paths(path.name, set(expected) | generated | {record, library}, files)
    for name, data in expected.items():
        check(files[name] == data, f"Changed runtime wheel entry {name}")
    for name in generated:
        check(b"/tmp/" not in files[name], f"Absolute build path in {name}")
    check_record(files, record)
    check_links(files)
    print(f"{path.name} passed ({len(files)} files)")


def inspect(path, tracked):
    project = tomllib.loads(tracked["pyproject.toml"].decode())["project"]
    if path.name == runtime_wheel.filename(project["version"]):
        return inspect_runtime(path, tracked, project)
    files = read_archive(path)
    name = "executorch-hailo"
    licenses = {"LICENSE", "THIRD_PARTY.md"}
    adapter = path.name.startswith("executorch_hailo_dfc-")
    if adapter:
        tracked = {p: tracked[ADAPTER + p] for p in ADAPTER_FILES}
        name = "executorch-hailo-dfc"
        licenses = {"LICENSE"}
    project = tomllib.loads(tracked["pyproject.toml"].decode())["project"]
    version = project["version"]
    module = name.replace("-", "_")
    package = f"{module}-{version}"
    if path.suffix == ".zip":
        check(not adapter, "Expected a full source archive")
        expected, generated = tracked, set()
    elif path.name == f"{package}.tar.gz":
        expected = {
            p: b
            for p, b in tracked.items()
            if adapter or p in CORE or p.startswith(("src/", "native/", "include/", "tests/"))
        }
        # uv_build canonicalizes pyproject.toml and keeps the original bytes.
        expected["pyproject.toml.orig"] = expected.pop("pyproject.toml")
        check(
            tomllib.loads(files["pyproject.toml"].decode())
            == tomllib.loads(tracked["pyproject.toml"].decode()),
            "Changed project configuration",
        )
        generated = {"PKG-INFO", "pyproject.toml"}
        metadata = "PKG-INFO"
    elif path.name == f"{package}-py3-none-any.whl":
        dist = f"{package}.dist-info/"
        expected = {p[4:]: b for p, b in tracked.items() if p.startswith(f"src/{module}/")}
        for notice in licenses:
            expected[dist + "licenses/" + notice] = tracked[notice]
        generated = {dist + entry for entry in ("METADATA", "WHEEL", "RECORD", "entry_points.txt")}
        check_record(files, dist + "RECORD")
        check_pure_wheel(files[dist + "WHEEL"])
        check_scripts(files[dist + "entry_points.txt"], project["scripts"])
        metadata = dist + "METADATA"
    else:
        raise ValueError(f"Unexpected artifact name: {path.name}")
    compare_paths(path.name, set(expected) | generated, files)
    check_links(files)
    for entry, data in expected.items():
        check(data == files[entry], f"Changed source: {entry}")
    if generated:
        fields = BytesParser().parsebytes(files[metadata])
        description = files[metadata].split(b"\n\n", 1)[-1]
        check(description.strip() == tracked[project["readme"]].strip(), "Changed package README")
        # uv inserts spaces after commas in the version specifier.
        check(
            [s.replace(" ", "") for s in fields.get_all("Requires-Python", [])]
            == [project["requires-python"].replace(" ", "")],
            "Unexpected Requires-Python",
        )
        check(
            fields["Name"] == name
            and fields["Version"] == version
            and fields["License-Expression"] == "MIT"
            and set(fields.get_all("License-File", [])) == licenses,
            "Unexpected distribution metadata",
        )
        extras = project.get("optional-dependencies", {})
        check(
            sorted(fields.get_all("Provides-Extra", [])) == sorted(extras),
            "Unexpected Provides-Extra",
        )
        requires = set(project["dependencies"])
        for extra, specs in extras.items():
            requires.update(f"{spec} ; extra == '{extra}'" for spec in specs)
        check(set(fields.get_all("Requires-Dist", [])) == requires, "Unexpected dependencies")
    print(f"{path.name} passed ({len(files)} files)")


def check_source(*, preview=False):
    files = reviewed_files(preview=preview)
    project = tomllib.loads(files["pyproject.toml"].decode())["project"]
    version = project["version"]
    check(
        project["optional-dependencies"]["runtime"] == [f"executorch-hailo-runtime=={version}"]
        and f'VERSION = "{version}"'.encode() in files["src/executorch_hailo/runtime.py"],
        "Runtime version mismatch",
    )
    check(
        f"project(ExecuTorchHailo VERSION {version} ".encode() in files["CMakeLists.txt"],
        "CMake version mismatch",
    )
    print(f"{'Working tree preview' if preview else 'Clean checkout'} passed ({len(files)} files)")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Include uncommitted source changes")
    parser.add_argument("artifacts", nargs="*", type=Path)
    args = parser.parse_args()
    files = check_source(preview=args.preview)
    for path in args.artifacts:
        inspect(path, files)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, tarfile.TarError, zipfile.BadZipFile) as error:
        raise SystemExit(str(error)) from None
