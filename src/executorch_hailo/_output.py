# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""Protect CLI inputs and publish only complete output files."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def check_output(path, inputs):
    if path.exists() and any(path.samefile(source) for source in inputs):
        raise ValueError(f"Choose a separate {path.suffix[1:].upper()} output path")


@contextmanager
def atomic_output(path):
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as file:
        yield file
        file.close()
        Path(file.name).replace(path)
