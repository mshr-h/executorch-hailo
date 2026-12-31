# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from examples.classification import export, preprocess
from examples.classification.__main__ import _labels, _rank
from examples.classification.export import WEIGHTS, classifier
from executorch_hailo import profile, register
from executorch_hailo.lowering import inspect_pte


def test_rank_logits():
    scores = torch.tensor([[0.0, -1024, -1010, -1000, -999, -998, -998]])
    indices, probabilities = _rank([scores], 1)
    assert indices == [[0, 5, 6, 4, 3]]
    assert probabilities.tolist() == [[1, 0, 0, 0, 0, 0, 0]]
    for bad in (0, scores.int(), scores.bool(), scores[:, :0], scores[0], scores * torch.inf):
        with pytest.raises(ValueError, match="logits"):
            _rank([bad], 1)


@pytest.mark.parametrize("model", WEIGHTS)
def test_export_rejects_unknown_weights(tmp_path, model):
    path = tmp_path / "unrecognized.pth"
    path.write_bytes(b"not a state dictionary")
    with pytest.raises(ValueError, match="Wrong checkpoint"):
        classifier(model, path)


def test_export_reports_bad_partition_option(monkeypatch, capsys):
    monkeypatch.setattr(export, "classifier", lambda *_: torch.nn.ReLU())
    args = ["export", "resnet18", "--weights", "unused", "--dry-run", "--min-partition-ops", "0"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        export.main()
    assert error.value.code == 2 and "min_partition_ops" in capsys.readouterr().err


def test_label_line_endings(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_bytes("red\u2028tomato\r\ngreen\nblue".encode())
    assert _labels(path) == ["red\u2028tomato", "green", "blue"]


@pytest.mark.parametrize(
    "preset,height,width,first,last",
    [
        ("resnet18", 128, 256, (72, 8), (183, 119)),
        ("mobilenet_v2", 256, 128, (2, 66), (125, 189)),
        ("rgb255", 128, 256, (71.75, 7.75), (183.25, 119.25)),
        ("rgb255", 1, 1, (0, 0), (0, 0)),
    ],
)
def test_rgb_and_crop(tmp_path, preset, height, width, first, last):
    # Red and green encode source coordinates at opposite corners of the crop.
    path = tmp_path / "test.png"
    y, x = np.indices((height, width), dtype=np.uint8)
    Image.fromarray(np.stack((x, y, np.full_like(x, 42)), axis=-1)).save(path)
    result = preprocess(path, preset)
    expected = torch.tensor([[*first, 42], [*last, 42]], dtype=torch.float32)
    if preset != "rgb255":
        expected = (expected / 255 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor(
            [0.229, 0.224, 0.225]
        )
    assert result.shape == (3, 224, 224) and result.is_contiguous()
    torch.testing.assert_close(result[:, [0, -1], [0, -1]].T, expected)


def test_resize_rounds_below_half_down(tmp_path):
    # The bilinear sample at (26, 48) is one float32 step below 0.5.
    path = tmp_path / "half.png"
    image = np.zeros((6, 2051, 3), dtype=np.uint8)
    image[0, 1024, 0] = image[1, 1023, 0] = 1
    Image.fromarray(image).save(path)
    result = preprocess(path, "resnet18")
    assert result[0, 26, 48].item() == pytest.approx(-0.485 / 0.229)


def test_grayscale_16_bit_png(tmp_path):
    path = tmp_path / "gray.png"
    Image.fromarray(np.full((8, 8), 32768, dtype=np.uint16)).save(path)
    assert torch.all(preprocess(path, "rgb255") == 128)


def test_image_dimension_limit(tmp_path):
    path = tmp_path / "panorama.png"
    Image.new("RGB", (16385, 4)).save(path)
    with pytest.raises(ValueError, match="16384"):
        preprocess(path, "rgb255")


def test_image_pixel_limit(tmp_path, monkeypatch):
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 16)
    with pytest.raises(ValueError, match="total pixel limit"):
        preprocess(path, "rgb255")


@pytest.mark.native
@pytest.mark.parametrize("fallback", ["portable", "xnnpack"])
def test_cpp_fallback(tmp_path, fallback):
    from executorch_hailo.lowering import Build, lower

    binary = os.getenv("HAILO_TEST_CLASSIFY_RUNNER")
    if not binary:
        pytest.skip("Set HAILO_TEST_CLASSIFY_RUNNER to the C++ classifier")

    class Classifier(torch.nn.Module):
        def forward(self, x):
            # Sum small integer pixels exactly regardless of the CPU reduction order.
            return x.mean((2, 3)).tanh()

    image, pte = tmp_path / "rgb.png", tmp_path / "model.pte"
    Image.new("RGB", (1, 1), (0, 2, 1)).save(image)
    model = Classifier()
    x = preprocess(image, "rgb255").unsqueeze(0)
    graph = torch.export.export(model, (x,))
    build = Build(tmp_path / "unused.npy", tmp_path / "out")
    pte.write_bytes(lower(graph, build, fallback=fallback, max_transfer_bytes=1).buffer)
    labels = tmp_path / "labels.txt"
    labels.write_bytes("赤\r\n緑\r\n青\r\n".encode())
    args = [binary, "--model", pte, "--image", image, "--preprocess", "rgb255", "--labels", labels]
    output = subprocess.check_output(args, env={**os.environ, "PATH": "/nonexistent"})
    assert b"\r" not in output
    output = output.decode()
    rows = [line.split() for line in output.splitlines()]
    assert [int(row[0]) for row in rows] == [1, 2, 0]
    assert [row[2] for row in rows] == ["緑", "青", "赤"]
    expected = model(x).softmax(1)[0, [1, 2, 0]]
    torch.testing.assert_close(torch.tensor([float(row[1]) for row in rows]), expected)
    labels.write_bytes(b"R\nG\nB\xff\n")
    result = subprocess.run(args, check=False, capture_output=True)
    assert result.returncode and b"UTF-8" in result.stderr


@pytest.fixture(scope="module")
def classifiers():
    if not os.getenv("HAILO_TEST_CLASSIFY_RUNNER"):
        pytest.skip("Set HAILO_TEST_CLASSIFY_RUNNER to the C++ classifier")
    paths = {}
    for name in WEIGHTS:
        path = os.getenv("HAILO_TEST_" + name.upper())
        paths[name] = os.path.abspath(path) if path else None
    if all(paths.values()):
        # Repacking a HEF can change the PTE bytes without changing the network.
        def networks(path):
            return [
                d["sha256"] for d in inspect_pte(path, verbose=True) if d["method"] == "forward"
            ]

        assert networks(paths["resnet18"]) != networks(paths["mobilenet_v2"]), (
            "ResNet-18 and MobileNetV2 must use different forward HEFs"
        )
    return paths


@pytest.mark.hardware
@pytest.mark.parametrize("model", WEIGHTS)
def test_classification_clients(tmp_path, model, classifiers, pytestconfig):
    pte = classifiers[model]
    if not pte:
        pytest.skip("Set HAILO_TEST_" + model.upper())
    binary = os.environ["HAILO_TEST_CLASSIFY_RUNNER"]
    image = tmp_path / "test.png"
    # Downsample stripes with an odd horizontal crop margin in both presets.
    y, x = np.indices((320, 364))
    Image.fromarray(np.stack((x % 2 * 255, y, x + y), axis=-1).astype(np.uint8)).save(image)
    args = ["--model", pte, "--image", str(image), "--preprocess", model]
    actual = subprocess.check_output(
        [binary, *args], text=True, env={**os.environ, "PATH": "/nonexistent"}
    )
    expected = subprocess.check_output(
        [sys.executable, "-m", "examples.classification", *args],
        text=True,
        cwd=pytestconfig.rootpath,
    )
    assert len(actual.splitlines()) == 5
    assert actual == expected
    program = register().load_program(pte)
    method = program.load_method("forward")
    with profile() as stats:
        (scores,) = method.execute([preprocess(image, model).unsqueeze(0)])
    assert stats["calls"] > 0
    assert scores.shape == (1, 1000)
