# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Little-endian delegate metadata. Keep in sync with native/metadata.h."""

import hashlib
import math
import struct
from dataclasses import dataclass

VERSION = 2
TARGET = "hailo8l"
MAX_BATCH_SIZE = 63
MAX_PAGE = 65536
MAX_BYTES = 1 << 30


def check_page(page_size):
    if type(page_size) is not int or page_size not in (4096, 16384, 65536):
        raise ValueError("page_size must be 4096, 16384 or 65536 bytes")
    return page_size


def scratch_size(elements, batch, page_size=MAX_PAGE, *, itemsize=4):
    check_page(page_size)
    stride = (elements * itemsize + page_size - 1) // page_size * page_size
    if not 0 < stride * batch <= MAX_BYTES:
        raise ValueError("Invalid stream size")
    return stride * batch + page_size


_HEADER = struct.Struct("<4sBBBBB32sB")
_PORT = struct.Struct("<BBBBH")
# ID, dtype ID, rank. NMS has two logical tensors for a single HEF stream.
_LAYOUTS = {
    "nchw": (1, 1, 4),
    "nc": (2, 1, 2),
    "fcr": (3, 1, 4),
    "nms": (4, 1, 3),
    "count": (5, 2, 1),
    "nhwc": (6, 1, 4),
}
_BY_ID = {value[0]: name for name, value in _LAYOUTS.items()}


@dataclass(frozen=True)
class Port:
    layout: str
    shape: tuple[int, ...]
    name: str = ""
    classes: int = 0
    quantized: bool = False

    @property
    def dtype(self):
        if self.quantized:
            return "uint8"
        return "int64" if self.layout == "count" else "float32"

    @property
    def frame_elements(self):
        if self.layout == "nms":
            return self.classes * (1 + 5 * self.shape[1])
        return math.prod(self.shape[1:])

    def scratch(self, page_size):
        return scratch_size(
            self.frame_elements, self.shape[0], page_size, itemsize=1 if self.quantized else 4
        )

    def encode(self):
        layout, dtype, rank = _LAYOUTS[self.layout]
        return (
            _PORT.pack(layout, 3 if self.quantized else dtype, rank, len(self.name), self.classes)
            + struct.pack(f"<{rank}I", *self.shape)
            + self.name.encode("ascii")
        )


@dataclass(frozen=True)
class Metadata:
    digest: bytes
    batch: int
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    page_size: int = MAX_PAGE

    @property
    def scratch(self):
        return [
            p.scratch(self.page_size) for p in self.inputs + self.outputs if p.layout != "count"
        ]

    @property
    def key(self):
        return "hailo.hef." + self.digest.hex()

    def __post_init__(self):
        check_page(self.page_size)
        if (
            len(self.digest) != 32
            or type(self.batch) is not int
            or not 1 <= self.batch <= MAX_BATCH_SIZE
            or not 1 <= len(self.inputs) <= 255
            or not 1 <= len(self.outputs) <= 255
        ):
            raise ValueError("Invalid delegate header")
        ports = self.inputs + self.outputs
        names = set()
        for p in ports:
            if (
                p.layout not in _LAYOUTS
                or len(p.shape) != _LAYOUTS[p.layout][2]
                or any(type(d) is not int or d < 1 for d in p.shape)
                or p.shape[0] != self.batch
                or math.prod(p.shape) > MAX_BYTES // 4
                or not isinstance(p.name, str)
                or not p.name.isascii()
                or len(p.name) >= 128
                or "\0" in p.name
                or p.name in names
                or type(p.quantized) is not bool
                or p.quantized != self.inputs[0].quantized
                or (p.quantized and p.layout not in ("nc", "nhwc"))
                or type(p.classes) is not int
                or (p.layout != "nms" and p.classes)
            ):
                raise ValueError("Invalid delegate port")
            if p.name:
                names.add(p.name)
        if self.inputs[0].layout == "fcr":
            if any(p.layout != "fcr" or not p.name for p in ports):
                raise ValueError("Expected named FCR ports")
        elif len(self.inputs) != 1 or self.inputs[0].layout not in ("nchw", "nhwc"):
            raise ValueError("Expected a single NCHW image")
        elif self.outputs[0].layout == "nms":
            boxes = self.outputs[0]
            if (
                len(self.outputs) != 2
                or self.outputs[1] != Port("count", (self.batch,))
                or not 1 <= boxes.classes <= 4096
                or boxes.shape[1] > 4096
                or boxes.shape[2] != 6
            ):
                raise ValueError("Invalid NMS ports")
        elif any(
            p.layout not in ("nc", "nhwc" if p.quantized else "nchw") or not p.name
            for p in self.outputs
        ):
            raise ValueError("Expected named NC or NCHW outputs")
        for p in ports:
            p.scratch(self.page_size)

    def encode(self):
        header = _HEADER.pack(
            b"ETHL",
            VERSION,
            1,
            self.batch,
            len(self.inputs),
            len(self.outputs),
            self.digest,
            self.page_size.bit_length() - 1,
        )
        body = header + b"".join(p.encode() for p in self.inputs + self.outputs)
        return body + hashlib.sha256(body).digest()

    @classmethod
    def decode(cls, data):
        if len(data) < _HEADER.size + 32 or data[:4] != b"ETHL" or data[4] != VERSION:
            raise ValueError("Unsupported HailoDelegate format. Repack the HEF with this version")
        body = data[:-32]
        if hashlib.sha256(body).digest() != data[-32:]:
            raise ValueError("Delegate metadata checksum mismatch")
        _, _, target, batch, ni, no, digest, page_shift = _HEADER.unpack_from(body)
        if target != 1:
            raise ValueError("Expected Hailo-8L metadata")
        offset = _HEADER.size
        if page_shift not in (12, 14, 16):
            raise ValueError("Invalid delegate page_size")
        ports = []
        try:
            for _ in range(ni + no):
                code, dtype, rank, length, classes = _PORT.unpack_from(body, offset)
                offset += _PORT.size
                layout = _BY_ID[code]
                if (code, 1 if dtype == 3 else dtype, rank) != _LAYOUTS[layout]:
                    raise ValueError("Invalid delegate type or rank")
                shape = struct.unpack_from(f"<{rank}I", body, offset)
                offset += rank * 4
                name = body[offset : offset + length].decode("ascii")
                offset += length
                ports.append(Port(layout, shape, name, classes, dtype == 3))
        except (KeyError, struct.error, UnicodeError) as error:
            raise ValueError("Invalid delegate metadata") from error
        if offset != len(body):
            raise ValueError("Invalid delegate metadata size")
        return cls(digest, batch, tuple(ports[:ni]), tuple(ports[ni:]), 1 << page_shift)
