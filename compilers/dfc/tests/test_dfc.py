# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Protocol and environment checks that need no SDK or device."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import chdir
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import onnx
from onnx import helper

from executorch_hailo_dfc.launcher import worker_environment
from executorch_hailo_dfc.worker import compile_model, initialize, load_request, stream_names

# Extend only with a matching public reference in the adapter README.
RUNNER_API = (
    "translate_onnx_model",
    "get_hn",
    "save_har",
    "load_model_script",
    "optimize",
    "compile",
)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.layers = {
            "last": {"type": "output_layer", "original_names": ["out1"], "input": ["net/b"]},
            "hidden": {"type": "conv", "original_names": ["out0"], "input": ["net/hidden"]},
            "first": {"type": "output_layer", "original_names": ["out0"], "input": ["net/a"]},
        }
        self.request = {
            "version": 2,
            "target": "hailo8l",
            "settings": {"optimization_level": 2, "compression_level": 0},
            "tensors": {
                "image": {"dtype": "float32", "layout": "nchw", "shape": [1, 3, 8, 8]},
                "out0": {"dtype": "float32", "layout": "nc", "shape": [1, 192]},
                "out1": {"dtype": "float32", "layout": "nchw", "shape": [1, 3, 8, 8]},
            },
            "onnx": "graph.onnx",
            "input": "image",
            "outputs": ["out0", "out1"],
            "calibration": str(self.root / "calibration.npy"),
        }

    def write_graph(self):
        def port(name):
            shape = self.request["tensors"][name]["shape"]
            return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)

        nodes = [
            helper.make_node("Flatten", ["image"], ["out0"]),
            helper.make_node("Relu", ["image"], ["out1"]),
        ]
        graph = helper.make_graph(nodes, "test", [port("image")], [port("out0"), port("out1")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, self.root / "graph.onnx")

    def test_request(self):
        path = self.root / "request.json"
        path.write_text(json.dumps(self.request))
        with self.assertRaises(FileNotFoundError):
            load_request(path)
        (self.root / "graph.onnx").touch()
        Path(self.request["calibration"]).touch()
        self.assertEqual(load_request(path), self.request)
        for bad in (
            {"version": True},
            {"version": 1},
            {"version": 2.0},
            {"onnx": "../other.onnx"},
            {"calibration": "relative.npy"},
            {"outputs": ["out0", "out0"]},
            {"outputs": []},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                path.write_text(json.dumps(self.request | bad))
                load_request(path)

    def test_v2_metadata(self):
        from executorch_hailo_dfc.worker import SETTINGS, verify_contract, verify_graph

        request = self.request
        verify_contract(request)
        for key, bad in [
            ("target", "other"),
            ("settings", dict(SETTINGS, compression_level=False)),
            ("tensors", {}),
        ]:
            with self.assertRaises(ValueError):
                verify_contract(request | {key: bad})

        self.write_graph()
        with chdir(self.root):
            samples = np.zeros(request["tensors"]["image"]["shape"], dtype=np.float32)
            with self.assertRaisesRegex(ValueError, "Calibration"):
                verify_graph(request, samples.transpose(0, 2, 3, 1))
            request["tensors"]["out0"]["shape"] = [1, 4]
            with self.assertRaisesRegex(ValueError, "tensor mismatch"):
                verify_graph(request, samples)

    def test_bad_mapping(self):
        for names, inputs in [
            (["out0"], ["net/b"]),
            ([], ["net/b"]),
            (["out1"], ["net/a"]),
            (["out1"], ["net/b", "net/c"]),
        ]:
            with self.subTest(names=names, inputs=inputs), self.assertRaises(ValueError):
                self.layers["last"].update(original_names=names, input=inputs)
                stream_names(self.layers, ["out0", "out1"])

    def test_malformed_layers(self):
        for layer in (
            None,
            {"type": "output_layer"},
            {"type": "output_layer", "original_names": "out0", "input": ["stream"]},
            {"type": "output_layer", "original_names": ["out0"], "input": "s"},
        ):
            with self.subTest(layer=layer), self.assertRaises(ValueError):
                stream_names({"out": layer}, ["out0"])

    def test_ambiguous_output(self):
        with self.assertRaisesRegex(ValueError, "output layer count"):
            stream_names(self.layers, ["out0"])
        self.layers["other"] = dict(self.layers["first"])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            stream_names(self.layers, ["out0"])

    def test_layout_streams_and_digest(self):
        runner = Mock(spec_set=RUNNER_API)
        runner.get_hn.return_value = {"layers": self.layers}
        runner.compile.return_value = b"mock-hef"
        self.write_graph()
        shape = (1024, *self.request["tensors"]["image"]["shape"][1:])
        data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        with chdir(self.root):
            np.save("calibration.npy", data)
            compile_model(self.request, runner)
            runner.translate_onnx_model.assert_called_once_with(
                "graph.onnx", "vision", start_node_names=["image"], end_node_names=["out0", "out1"]
            )
            runner.get_hn.assert_called_once_with()
            runner.load_model_script.assert_called_once_with(
                "model_optimization_flavor(optimization_level=2, compression_level=0)\n"
            )
            runner.compile.assert_called_once_with()
            (calibration,) = runner.optimize.call_args.args
            self.assertTrue(calibration.flags.c_contiguous)
            np.testing.assert_array_equal(calibration, data.transpose(0, 2, 3, 1))
            result = json.loads(Path("streams.json").read_text())
            self.assertEqual(result["version"], 2)
            self.assertEqual(result["tensors"], self.request["tensors"])
            self.assertEqual(result["outputs"], {"out0": "net/a", "out1": "net/b"})
            self.assertEqual(Path("network.hef").read_bytes(), b"mock-hef")
            self.assertEqual(result["sha256"], hashlib.sha256(b"mock-hef").hexdigest())

    def test_compiler_leaves_gpu_initialization_to_sdk(self):
        sdk = Mock(spec_set=["ClientRunner"])
        with (
            patch.dict(sys.modules, {"hailo_sdk_client": sdk, "tensorflow": None}),
            patch("executorch_hailo_dfc.worker.version", return_value="3.34.0"),
        ):
            runner, info = initialize()
        sdk.ClientRunner.assert_called_once_with(hw_arch="hailo8l")
        self.assertIs(runner, sdk.ClientRunner.return_value)
        self.assertNotIn("gpu", info)

    def test_probe_requires_visible_gpu(self):
        tf = Mock()
        tf.config.list_physical_devices.return_value = []
        with (
            patch.dict(sys.modules, {"hailo_sdk_client": Mock(), "tensorflow": tf}),
            patch("executorch_hailo_dfc.worker.version", return_value="3.34.0"),
            self.assertRaisesRegex(RuntimeError, "visible CUDA GPU"),
        ):
            initialize(probe=True)
        tf.config.list_physical_devices.assert_called_once_with("GPU")

    def test_probe_omits_device_details(self):
        tf = MagicMock(__version__="2.18.0")
        tf.config.list_physical_devices.return_value = [object()]
        tf.matmul.return_value.device = "/device:GPU:0"
        tf.matmul.return_value.numpy.return_value = np.full((2, 2), 2)
        with (
            patch.dict(sys.modules, {"hailo_sdk_client": Mock(), "tensorflow": tf}),
            patch("executorch_hailo_dfc.worker.version", return_value="3.34.0"),
        ):
            _, info = initialize(probe=True)
        self.assertEqual(info["version"], 2)
        self.assertNotIn("protocols", info)
        self.assertEqual(info["tensorflow"], "2.18.0")
        self.assertNotIn("gpu", info)
        tf.config.experimental.get_device_details.assert_not_called()

    def test_missing_sdk(self):
        with (
            patch("executorch_hailo_dfc.worker.version", side_effect=PackageNotFoundError),
            self.assertRaisesRegex(RuntimeError, "local SDK wheel"),
        ):
            initialize()

    def test_sdk_version(self):
        with (
            patch("executorch_hailo_dfc.worker.version", return_value="0"),
            self.assertRaisesRegex(RuntimeError, "Expected DFC"),
        ):
            initialize()

    def test_isolated_cuda(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            worker_environment(self.root)
        cuda = self.root / "nvidia" / "cuda_nvcc"
        (cuda / "bin").mkdir(parents=True)
        (cuda / "bin" / "ptxas").touch()
        (cuda / "lib").mkdir()
        overrides = {
            "HAILO_TEST_OPTION": "ignore",
            "XLA_FLAGS": "--ignore",
            "CUDA_VISIBLE_DEVICES": "-1",
            "LD_LIBRARY_PATH": "/other",
            "PYTHONPATH": "/tmp",
        }
        with patch.dict(os.environ, overrides):
            env = worker_environment(self.root)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")
            self.assertEqual(env["LD_LIBRARY_PATH"], str(cuda / "lib"))
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str(cuda / "bin"))
            self.assertFalse(any(key.startswith("HAILO_") for key in env))
            self.assertNotIn("XLA_FLAGS", env)
            self.assertNotIn("PYTHONPATH", env)
            self.assertTrue(env["USER"])
            self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/other")


if __name__ == "__main__":
    unittest.main()
