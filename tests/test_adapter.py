# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Exercise the adapter protocol with an isolated executable."""

import json
import os
import sys
import time
from pathlib import Path

import pytest

from executorch_hailo.__main__ import main
from executorch_hailo.compiler import Build, CompilerError, check_compiler, compile_graph, invoke

INFO = {
    "version": 2,
    "capabilities": {
        "input": {"dtype": "float32", "layout": "nchw", "batch": 1},
        "min_calibration_samples": 4,
        "output_layouts": ["nc", "nchw"],
        "settings": {"level": 2},
    },
    "adapter": "synthetic",
    "adapter_version": "1.0",
    "compiler_version": "2.0",
    "target": "hailo8l",
}


def executable(tmp_path, script):
    tool = tmp_path / "fake compiler"
    tool.write_text(
        f"#!{sys.executable}\nimport json, os, sys\nfrom pathlib import Path\n" + script
    )
    tool.chmod(0o700)
    return tool


@pytest.mark.parametrize("problem", ["missing", "duplicate", "digest", "absent", "version", None])
def test_output_contract(tmp_path, problem):
    work = tmp_path / "output"
    work.mkdir()
    tool = executable(
        tmp_path,
        """
import hashlib
request = json.loads(Path(sys.argv[1]).read_text())
assert request["version"] == 2 and request["input"] == "image"
assert request["outputs"] == ["out0", "out1"]
data = b"synthetic"
Path("network.hef").write_bytes(data)
outputs = {"out1": "second", "out0": "first"}
result = {"version": 2, "tensors":request["tensors"], "outputs": outputs, "sha256": hashlib.sha256(data).hexdigest()}
"""
        + {
            "missing": 'del outputs["out1"]',
            "duplicate": 'outputs["out0"] = "second"',
            "digest": 'result["sha256"] = "mismatch"',
            "absent": 'del result["version"]',
            "version": 'result["version"] = 1',
            None: "",
        }[problem]
        + """
Path("streams.json").write_text(json.dumps(result))
""",
    )
    request = Build(tmp_path / "data.npy", work, tool).request()
    request.update(outputs=["out0", "out1"], tensors={}, settings={})
    if problem:
        with pytest.raises(ValueError, match="digest|stream|version"):
            invoke(request)
    else:
        assert invoke(request) == (b"synthetic", ["first", "second"])
        spec = json.loads((work / "request.json").read_text())
        assert "compiler" not in spec and "timeout_s" not in spec


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ("hello", "Invalid JSON"),
        ("null", "version"),
        (json.dumps(dict(INFO, version=1)), "version"),
        (json.dumps(dict(INFO, version=2.0)), "version"),
        (json.dumps(dict(INFO, capabilities=None)), "float32"),
        (json.dumps(dict(INFO, target="other")), "target"),
        (json.dumps(dict(INFO, compiler_version=None)), "compiler_version"),
    ],
)
def test_invalid_probe(tmp_path, response, message):
    tool = executable(tmp_path, f"print({response!r})")
    with pytest.raises(ValueError, match=message):
        check_compiler(tool)


def test_probe_environment(tmp_path, monkeypatch, capsys):
    remove = (
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "PYTHONHOME",
        "CUDA_HOME",
        "XLA_FLAGS",
        "LD_LIBRARY_PATH",
    )
    for name in remove:
        monkeypatch.setenv(name, "/unexpected")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    tool = executable(
        tmp_path,
        f"""
assert sys.argv[1:] == ["--check"]
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert os.environ["PYTHONNOUSERSITE"] == "1"
assert os.environ["PATH"].split(os.pathsep)[0] == str(Path(sys.argv[0]).parent)
assert not set({remove!r}).intersection(os.environ)
print(json.dumps(dict({INFO!r}, directory=os.getcwd(), gpu="private-device")))
""",
    )
    monkeypatch.setenv("HAILO_HEF_COMPILER", str(tool))
    args = ["executorch-hailo", "check-compiler"]
    monkeypatch.setattr(sys, "argv", args)
    main()
    assert json.loads(capsys.readouterr().out) == INFO
    assert check_compiler(tool) == INFO
    monkeypatch.setattr(sys, "argv", [*args, "--verbose"])
    main()
    info = json.loads(capsys.readouterr().out)
    assert not Path(info.pop("directory")).exists()
    assert info.pop("gpu") == "private-device"
    assert info == INFO
    assert all(os.environ[name] == "/unexpected" for name in remove)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_probe_error_before_export(tmp_path, monkeypatch, capsys):
    tool = executable(tmp_path, 'sys.exit("GPU unavailable")')
    monkeypatch.setenv("HAILO_HEF_COMPILER", "/missing")
    monkeypatch.setattr(
        sys, "argv", ["executorch-hailo", "check-compiler", "--compiler", str(tool)]
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "GPU unavailable" not in message and "--verbose" in message
    request = Build(tmp_path / "absent.npy", tmp_path / "out", tool).request()
    with pytest.raises(RuntimeError, match="compiler check") as failure:
        compile_graph(None, request, None)
    assert "GPU unavailable" not in str(failure.value)
    assert not (tmp_path / "out").exists()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--verbose"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "GPU unavailable" in capsys.readouterr().err


def test_failure_log_stays_in_work_directory(tmp_path):
    tool = executable(tmp_path, "sys.exit('private compilation details')")
    request = Build(tmp_path, tmp_path, tool).request()
    with pytest.raises(CompilerError, match="Compiler exited.*compiler.log") as failure:
        invoke(dict(request, outputs=["out0"], tensors={}, settings={}))
    assert failure.value.stage == "compilation"
    assert "private compilation details" not in str(failure.value)
    assert str(tmp_path) not in str(failure.value)
    assert "private compilation details" in (tmp_path / "compiler.log").read_text()


@pytest.mark.parametrize("timeout", [True, 0, -1, float("nan"), float("inf"), "10"])
def test_bad_deadline(tmp_path, timeout):
    with pytest.raises(ValueError, match="timeout_s"):
        Build(tmp_path, tmp_path, tmp_path, timeout_s=timeout).request()


def test_timeout_stops_worker_group(tmp_path):
    tool = executable(
        tmp_path,
        """
import time
if os.fork() == 0:
    Path("started").touch()
    time.sleep(1)
    Path("leaked").touch()
else:
    time.sleep(10)
""",
    )
    request = Build(tmp_path, tmp_path, tool, timeout_s=0.6).request()
    with pytest.raises(RuntimeError, match="timed out.*compiler.log"):
        invoke(dict(request, outputs=["out0"], tensors={}, settings={}))
    assert (tmp_path / "started").exists()
    time.sleep(1)
    assert not (tmp_path / "leaked").exists()


def test_check_timeout(tmp_path):
    tool = executable(tmp_path, "import time\ntime.sleep(10)")
    with pytest.raises(RuntimeError, match="timed out.*compiler check"):
        check_compiler(tool, timeout_s=0.2)


@pytest.mark.parametrize(
    "problem",
    [
        {"input": {"dtype": "float32", "layout": "nchw", "batch": True}},
        {"min_calibration_samples": 0},
        {"output_layouts": ["unsupported"]},
        {"settings": {"level": "secret"}},
    ],
)
def test_bad_capabilities(tmp_path, problem):
    info = dict(INFO, capabilities=INFO["capabilities"] | problem)
    with pytest.raises(ValueError):
        check_compiler(executable(tmp_path, f"print({json.dumps(info)!r})"))


def test_validated_cache(tmp_path, monkeypatch):
    import numpy as np

    from executorch_hailo import compiler

    def export(module, samples, path):
        path.write_bytes(b"same graph")
        return ["out0"], [(1, 5)]

    monkeypatch.setattr(compiler, "export_onnx", export)
    monkeypatch.setattr(compiler, "versions", lambda: {"onnx": "test"})
    tool = executable(
        tmp_path,
        f"info={INFO!r}"
        + """
import hashlib
if sys.argv[1]=="--check":
    print(json.dumps(info))
    sys.exit(0)
req=json.loads(Path(sys.argv[1]).read_text())
assert req["version"] == 2 and req["settings"] == {"level":2}
assert req["tensors"]["image"]=={"layout":"nchw","dtype":"float32","shape":[1,3,8,8]}
assert req["tensors"]["out0"]=={"layout":"nc","dtype":"float32","shape":[1,5]}
data=b"test"
Path("network.hef").write_bytes(data)
result=dict(version=2,tensors=req["tensors"],outputs={"out0":"net/logits"},sha256=hashlib.sha256(data).hexdigest())
Path("streams.json").write_text(json.dumps(result))
Path("invoked").touch()
""",
    )
    src = tmp_path / "data.npy"
    cache = tmp_path / "cache"

    def build(name):
        output = tmp_path / name
        opts = Build(src, output, tool, cache_dir=cache)
        assert compile_graph(None, opts.request(), (1, 3, 8, 8)) == (b"test", ["net/logits"])
        info = json.loads((output / "manifest.json").read_text())
        assert info["cache_hit"] != (output / "invoked").exists()
        assert str(tmp_path) not in json.dumps(info)
        return info

    np.save(src, np.zeros((4, 3, 8, 8), dtype=np.float32))
    a = build("first")
    b = build("again")
    assert not a["cache_hit"] and b["cache_hit"] and a["cache_key"] == b["cache_key"]
    assert a["protocol"] == 2
    (cache / a["cache_key"] / "network.hef").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        build("invalid")
    np.save(src, np.ones((4, 3, 8, 8), dtype=np.float32))
    c = build("new_dataset")
    assert not c["cache_hit"] and c["cache_key"] != a["cache_key"]
    np.save(src, np.ones((3, 3, 8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="at least 4"):
        build("too_small")


def test_error_stage_and_result_metadata(tmp_path):
    script = 'Path("failure.json").write_text(json.dumps({"stage":"initialization"}))\nsys.exit(2)'
    tool = executable(tmp_path, script)
    req = Build(tmp_path, tmp_path, tool).request() | {
        "outputs": ["out0"],
        "tensors": {},
        "settings": {},
    }
    with pytest.raises(CompilerError) as error:
        invoke(req)
    assert error.value.stage == "initialization"
    executable(
        tmp_path,
        """
Path("network.hef").write_bytes(b"sample")
Path("streams.json").write_text(json.dumps({"version":2,"tensors":{"image":{"shape":[True,3,8,8]}}}))
""",
    )
    with pytest.raises(ValueError, match="tensor metadata"):
        invoke(dict(req, tensors={"image": {"shape": [1, 3, 8, 8]}}, settings={}))
