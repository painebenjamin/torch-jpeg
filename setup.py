#!/usr/bin/env python
"""
Build script for TorchJPEG - Unified JPEG encoding/decoding with PyTorch support.

This package provides:
- CPU backend: libjpeg-turbo (TurboJPEG) - pure Python with ctypes
- GPU backend: NVIDIA nvJPEG - C++ extension with CUDA

The GPU extension is optional and only built when CUDA is available.

Copyright (c) 2018-2025 Lilo Huang <kuso.cc@gmail.com>
Copyright (c) 2020-2021 Jason Dsouza
Copyright (c) 2020-2025 Usingnet <developer@usingnet.com>
Copyright (c) 2025 Benjamin Paine <painebenjamin@gmail.com>

Licensed under the MIT License.
"""

import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# Base version - suffixes will be appended for CUDA/torch version
BASE_VERSION = "0.1.2"


def get_cuda_version():
    """Detect CUDA version and return as string like 'cu128' for CUDA 12.8."""
    # Try nvcc first
    try:
        result = subprocess.run(
            ["nvcc", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        # Parse output like "Cuda compilation tools, release 12.4, V12.4.131"
        match = re.search(r"release (\d+)\.(\d+)", result.stdout)
        if match:
            major, minor = match.groups()
            return f"cu{major}{minor}"
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    # Try reading from CUDA path
    cuda_path = get_cuda_path()
    if cuda_path:
        # Check version.json (CUDA 11+)
        version_json = os.path.join(cuda_path, "version.json")
        if os.path.exists(version_json):
            try:
                import json
                with open(version_json) as f:
                    data = json.load(f)
                    version = data.get("cuda", {}).get("version", "")
                    match = re.match(r"(\d+)\.(\d+)", version)
                    if match:
                        major, minor = match.groups()
                        return f"cu{major}{minor}"
            except Exception:
                pass

        # Try parsing from path name (e.g., /usr/local/cuda-12.4)
        match = re.search(r"cuda-?(\d+)\.?(\d+)?", cuda_path)
        if match:
            major = match.group(1)
            minor = match.group(2) or "0"
            return f"cu{major}{minor}"

    return None


def get_turbojpeg_version():
    """Detect libjpeg-turbo version and return a version suffix like 'tj212'."""
    # Try pkg-config first
    try:
        result = subprocess.run(
            ["pkg-config", "--modversion", "libturbojpeg"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            version = result.stdout.strip()
            match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
            if match:
                major, minor, patch = match.groups()
                return f"tj{major}{minor}{patch}"
    except FileNotFoundError:
        pass

    # Try dpkg on Debian/Ubuntu
    for pkg_name in ["libturbojpeg", "libturbojpeg0", "libjpeg-turbo8"]:
        try:
            result = subprocess.run(
                ["dpkg-query", "-W", "-f=${Version}", pkg_name],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                version = result.stdout.strip()
                match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
                if match:
                    major, minor, patch = match.groups()
                    return f"tj{major}{minor}{patch}"
        except FileNotFoundError:
            pass

    return None


def get_torch_version():
    """Get PyTorch version string like 'torch2.5'."""
    try:
        import torch
        version = torch.__version__
        # Parse version like "2.5.0+cu124" or "2.5.0"
        match = re.match(r"(\d+)\.(\d+)", version)
        if match:
            major, minor = match.groups()
            return f"torch{major}.{minor}"
    except ImportError:
        pass
    return "torch2.0"  # Default fallback


def get_version():
    """Get full version string with optional suffixes."""
    cuda_suffix = get_cuda_version()
    torch_suffix = get_torch_version()
    tj_suffix = get_turbojpeg_version()
    
    suffixes = []
    if cuda_suffix:
        suffixes.append(cuda_suffix)
    if torch_suffix:
        suffixes.append(torch_suffix)
    if tj_suffix:
        suffixes.append(tj_suffix)
    
    if suffixes:
        return f"{BASE_VERSION}+{'.'.join(suffixes)}"
    return BASE_VERSION


def get_cuda_path():
    """Find CUDA installation path."""
    # Check environment variable first
    cuda_path = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if cuda_path and os.path.exists(cuda_path):
        return cuda_path

    # Check common locations
    common_paths = [
        "/usr/local/cuda",
        "/usr/local/cuda-12",
        "/usr/local/cuda-11",
    ]

    for path in common_paths:
        if os.path.exists(path):
            return path

    return None


def get_torch_include_paths():
    """Get PyTorch include directories."""
    try:
        from torch.utils.cpp_extension import include_paths
        return include_paths()
    except ImportError:
        return []


def get_torch_library_paths():
    """Get PyTorch library directories."""
    try:
        from torch.utils.cpp_extension import library_paths
        return library_paths()
    except ImportError:
        return []


def cuda_available():
    """Check if CUDA is available for building the GPU extension."""
    try:
        import torch
        if not torch.cuda.is_available():
            return False
    except ImportError:
        return False
    
    cuda_path = get_cuda_path()
    if not cuda_path:
        return False
    
    # Check for nvjpeg header
    nvjpeg_header = os.path.join(cuda_path, "include", "nvjpeg.h")
    if not os.path.exists(nvjpeg_header):
        return False
    
    return True


class TorchJPEGBuildExt(build_ext):
    """Custom build extension that handles CUDA and PyTorch library configuration."""

    def build_extensions(self):
        # Customize compiler flags
        for ext in self.extensions:
            if self.compiler.compiler_type == "unix":
                # Get torch library path for rpath
                torch_lib_paths = get_torch_library_paths()
                torch_lib_path = torch_lib_paths[0] if torch_lib_paths else ""
                
                # Add rpath so the extension can find bundled libraries and torch libs
                ext.extra_link_args.extend([
                    "-Wl,-rpath,$ORIGIN/torchjpeg_libs",
                    "-Wl,-rpath,$ORIGIN",
                ])
                if torch_lib_path:
                    ext.extra_link_args.append(f"-Wl,-rpath,{torch_lib_path}")
        super().build_extensions()


def get_cuda_extension():
    """Configure the nvjpeg extension module (GPU backend)."""
    import torch
    
    cuda_path = get_cuda_path()

    if platform.system() == "Linux":
        include_dirs = [
            "include",
            numpy.get_include(),
        ] + get_torch_include_paths()
        
        library_dirs = get_torch_library_paths()
        libraries = ["cudart", "nvjpeg", "c10", "torch", "torch_cpu", "torch_python"]
        extra_compile_args = ["-std=c++17", "-O3", "-D_GLIBCXX_USE_CXX11_ABI=0"]
        extra_link_args = []

        # Check if torch was built with CXX11 ABI
        if torch._C._GLIBCXX_USE_CXX11_ABI:
            extra_compile_args = ["-std=c++17", "-O3", "-D_GLIBCXX_USE_CXX11_ABI=1"]

        if cuda_path:
            include_dirs.append(os.path.join(cuda_path, "include"))
            library_dirs.append(os.path.join(cuda_path, "lib64"))

        return Extension(
            "_torchjpeg_cuda",  # Underscore prefix - internal module
            sources=["torchjpeg_cuda.cpp", "src/x86/JpegCoder.cpp"],
            include_dirs=include_dirs,
            define_macros=[("JPEGCODER_ARCH", "x86")],
            library_dirs=library_dirs,
            libraries=libraries,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )

    elif platform.system() == "Windows":
        if not cuda_path:
            raise RuntimeError(
                "CUDA_PATH environment variable not set. "
                "Please install CUDA Toolkit and set CUDA_PATH."
            )

        cuda_include = os.path.join(cuda_path, "include")
        if platform.machine().endswith("64"):
            cuda_lib = os.path.join(cuda_path, "lib", "x64")
        else:
            cuda_lib = os.path.join(cuda_path, "lib", "Win32")

        return Extension(
            "_torchjpeg_cuda",
            sources=["torchjpeg_cuda.cpp", "src/x86/JpegCoder.cpp"],
            include_dirs=["include", numpy.get_include(), cuda_include] + get_torch_include_paths(),
            define_macros=[("JPEGCODER_ARCH", "x86")],
            library_dirs=[cuda_lib] + get_torch_library_paths(),
            libraries=["cudart", "nvjpeg", "c10", "torch", "torch_cpu", "torch_python"],
            extra_compile_args=["/std:c++17"],
        )

    else:
        raise RuntimeError(f"Unsupported platform: {platform.system()}")


def get_extensions():
    """Get list of extensions to build."""
    extensions = []
    
    # Only build CUDA extension if CUDA is available
    if cuda_available():
        print("CUDA detected - building GPU extension (nvJPEG)")
        extensions.append(get_cuda_extension())
    else:
        print("CUDA not detected - GPU extension will not be built")
        print("CPU backend (TurboJPEG) will still be available")
    
    return extensions


# Get extensions
ext_modules = get_extensions()

# Setup kwargs
setup_kwargs = {
    "version": get_version(),
    "packages": ["torchjpeg"],
}

# Only add extension-related options if we have extensions
if ext_modules:
    setup_kwargs["ext_modules"] = ext_modules
    setup_kwargs["cmdclass"] = {"build_ext": TorchJPEGBuildExt}

setup(**setup_kwargs)

