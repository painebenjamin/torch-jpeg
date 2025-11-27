"""
TorchJPEG: Unified JPEG encoding/decoding with PyTorch support.

This module provides hardware-accelerated JPEG operations using either:
- CPU: libjpeg-turbo (via TurboJPEG)
- GPU: NVIDIA nvJPEG library

The interface is designed to be consistent regardless of the backend used,
making it easy to switch between CPU and GPU implementations.

Copyright (c) 2018-2025 Lilo Huang <kuso.cc@gmail.com>
Copyright (c) 2020-2021 Jason Dsouza
Copyright (c) 2020-2025 Usingnet <developer@usingnet.com>
Copyright (c) 2025 Benjamin Paine <painebenjamin@gmail.com>

Licensed under the MIT License.
"""

# Import torch first to ensure its libraries are loaded
import torch  # noqa: F401

from torchjpeg.jpeg import JPEG
from torchjpeg.api import TorchJPEG, create_torch_jpeg
from torchjpeg.constants import (
    # Pixel formats (shared between CPU and GPU)
    TJPF_RGB,
    TJPF_BGR,
    TJPF_RGBX,
    TJPF_BGRX,
    TJPF_XBGR,
    TJPF_XRGB,
    TJPF_GRAY,
    TJPF_RGBA,
    TJPF_BGRA,
    TJPF_ABGR,
    TJPF_ARGB,
    TJPF_CMYK,
    # Chroma subsampling
    TJSAMP_444,
    TJSAMP_422,
    TJSAMP_420,
    TJSAMP_GRAY,
    TJSAMP_440,
    TJSAMP_411,
    TJSAMP_441,
    # Color spaces (CPU only)
    TJCS_RGB,
    TJCS_YCbCr,
    TJCS_GRAY,
    TJCS_CMYK,
    TJCS_YCCK,
    # Transform operations (CPU only)
    TJXOP_NONE,
    TJXOP_HFLIP,
    TJXOP_VFLIP,
    TJXOP_TRANSPOSE,
    TJXOP_TRANSVERSE,
    TJXOP_ROT90,
    TJXOP_ROT180,
    TJXOP_ROT270,
    # Flags (CPU only)
    TJFLAG_BOTTOMUP,
    TJFLAG_FASTUPSAMPLE,
    TJFLAG_FASTDCT,
    TJFLAG_ACCURATEDCT,
    TJFLAG_STOPONWARNING,
    TJFLAG_PROGRESSIVE,
    TJFLAG_LIMITSCANS,
)

__version__ = "0.1.0"
__author__ = "Benjamin Paine <painebenjamin@gmail.com>"
__credits__ = [
    "Lilo Huang <kuso.cc@gmail.com>",  # PyTurboJPEG original author
    "Jason Dsouza",  # nvjpeg-python original author
    "Usingnet <developer@usingnet.com>",  # nvjpeg-python maintainer
    "Benjamin Paine <painebenjamin@gmail.com>",  # TorchJPEG unified library
]

__all__ = [
    "JPEG",
    "TorchJPEG",
    "create_torch_jpeg",
    # Pixel formats
    "TJPF_RGB",
    "TJPF_BGR",
    "TJPF_RGBX",
    "TJPF_BGRX",
    "TJPF_XBGR",
    "TJPF_XRGB",
    "TJPF_GRAY",
    "TJPF_RGBA",
    "TJPF_BGRA",
    "TJPF_ABGR",
    "TJPF_ARGB",
    "TJPF_CMYK",
    # Chroma subsampling
    "TJSAMP_444",
    "TJSAMP_422",
    "TJSAMP_420",
    "TJSAMP_GRAY",
    "TJSAMP_440",
    "TJSAMP_411",
    "TJSAMP_441",
    # Color spaces
    "TJCS_RGB",
    "TJCS_YCbCr",
    "TJCS_GRAY",
    "TJCS_CMYK",
    "TJCS_YCCK",
    # Transform operations
    "TJXOP_NONE",
    "TJXOP_HFLIP",
    "TJXOP_VFLIP",
    "TJXOP_TRANSPOSE",
    "TJXOP_TRANSVERSE",
    "TJXOP_ROT90",
    "TJXOP_ROT180",
    "TJXOP_ROT270",
    # Flags
    "TJFLAG_BOTTOMUP",
    "TJFLAG_FASTUPSAMPLE",
    "TJFLAG_FASTDCT",
    "TJFLAG_ACCURATEDCT",
    "TJFLAG_STOPONWARNING",
    "TJFLAG_PROGRESSIVE",
    "TJFLAG_LIMITSCANS",
]

