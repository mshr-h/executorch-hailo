# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""ExecuTorch Hailo-8L delegate."""

from .runtime import VERSION as __version__
from .runtime import profile, register

__all__ = ["__version__", "profile", "register"]
