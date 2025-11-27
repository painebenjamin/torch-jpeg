#!/usr/bin/env python
"""
Bundle libraries into the TorchJPEG wheel.

This script copies the required shared libraries into the wheel:
- libjpeg-turbo: For CPU backend
- CUDA libraries (cudart, nvjpeg): For GPU backend (if available)

Copyright (c) 2025 Benjamin Paine <painebenjamin@gmail.com>
Licensed under the MIT License.
"""

import argparse
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile


def get_platform_tag():
    """Get the appropriate platform tag for the wheel."""
    system = platform.system()
    machine = platform.machine()
    
    if system == "Linux":
        # Map machine architecture to manylinux tag
        arch_map = {
            "x86_64": "x86_64",
            "aarch64": "aarch64",
            "armv7l": "armv7l",
            "i686": "i686",
        }
        arch = arch_map.get(machine, machine)
        # Use manylinux_2_17 for broad compatibility
        return f"manylinux_2_17_{arch}"
    elif system == "Darwin":
        # macOS - detect if ARM or Intel
        if machine == "arm64":
            return "macosx_11_0_arm64"
        else:
            return "macosx_10_9_x86_64"
    elif system == "Windows":
        if struct.calcsize("P") * 8 == 64:
            return "win_amd64"
        else:
            return "win32"
    else:
        return "any"


def rename_wheel_with_platform(wheel_path: Path, platform_tag: str) -> Path:
    """Rename a wheel file with the correct platform tag."""
    wheel_name = wheel_path.stem
    parts = wheel_name.split("-")
    
    if len(parts) >= 5:
        # Standard wheel name format
        parts[-1] = platform_tag
        new_name = "-".join(parts) + ".whl"
    else:
        # Fallback - append platform tag
        new_name = wheel_name.replace("-any", f"-{platform_tag}") + ".whl"
    
    new_path = wheel_path.parent / new_name
    return new_path


def get_turbojpeg_lib_path():
    """Find libjpeg-turbo library path."""
    system = platform.system()
    
    if system == "Linux":
        common_paths = [
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib64",
            "/usr/lib",
            "/opt/libjpeg-turbo/lib64",
            "/usr/local/lib",
        ]
        lib_name = "libturbojpeg.so.0"
    elif system == "Darwin":
        common_paths = [
            "/usr/local/opt/jpeg-turbo/lib",
            "/opt/homebrew/opt/jpeg-turbo/lib",
            "/opt/libjpeg-turbo/lib64",
        ]
        lib_name = "libturbojpeg.dylib"
    elif system == "Windows":
        common_paths = [
            "C:/libjpeg-turbo64/bin",
            "C:/libjpeg-turbo/bin",
        ]
        lib_name = "turbojpeg.dll"
    else:
        return None, None

    for path in common_paths:
        lib_path = os.path.join(path, lib_name)
        if os.path.exists(lib_path):
            return path, lib_name

    return None, None


def get_cuda_lib_path():
    """Find CUDA library path."""
    cuda_path = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if cuda_path:
        lib_path = os.path.join(cuda_path, "lib64")
        if os.path.exists(lib_path):
            return lib_path

    common_paths = [
        "/usr/local/cuda/lib64",
        "/usr/local/cuda-12/lib64",
        "/usr/local/cuda-11/lib64",
    ]

    for path in common_paths:
        if os.path.exists(path):
            return path

    return None


def find_library(lib_name: str, search_paths: list) -> Path | None:
    """Find a library file in the search paths."""
    for search_path in search_paths:
        path = Path(search_path)
        if not path.exists():
            continue
        # Look for the library (handle symlinks)
        for lib_file in path.glob(f"{lib_name}*"):
            if lib_file.is_file():
                # Follow symlink to get the real file
                real_path = lib_file.resolve()
                if real_path.exists():
                    return real_path
    return None


def patch_rpath(lib_path: Path, new_rpath: str):
    """Patch the RPATH of a library using patchelf (Linux only)."""
    if platform.system() != "Linux":
        return
    try:
        subprocess.run(
            ["patchelf", "--set-rpath", new_rpath, str(lib_path)],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"Warning: Failed to patch RPATH for {lib_path}: {e}")
    except FileNotFoundError:
        print("Warning: patchelf not found. RPATH not patched.")


def bundle_turbojpeg(libs_dir: Path) -> bool:
    """Bundle libjpeg-turbo libraries."""
    lib_dir, lib_name = get_turbojpeg_lib_path()
    if not lib_dir:
        print("Warning: Could not find libjpeg-turbo library")
        return False
    
    print(f"Using libjpeg-turbo from: {lib_dir}")
    
    system = platform.system()
    lib_path = Path(lib_dir) / lib_name
    
    if lib_path.is_symlink():
        # Get the real file
        real_lib = lib_path.resolve()
        dest = libs_dir / real_lib.name
        print(f"Bundling: {real_lib} -> {dest.name}")
        shutil.copy2(real_lib, dest)
        
        # Create symlink with the expected name
        symlink_dest = libs_dir / lib_name
        if not symlink_dest.exists():
            symlink_dest.symlink_to(dest.name)
            print(f"Created symlink: {lib_name} -> {dest.name}")
    else:
        dest = libs_dir / lib_name
        print(f"Bundling: {lib_path} -> {dest.name}")
        shutil.copy2(lib_path, dest)

    # On Linux, also copy any versioned symlinks
    if system == "Linux":
        for lib_file in Path(lib_dir).glob("libturbojpeg.so*"):
            if lib_file.is_symlink():
                continue
            dest = libs_dir / lib_file.name
            if not dest.exists():
                print(f"Bundling: {lib_file} -> {dest.name}")
                shutil.copy2(lib_file, dest)

    return True


def bundle_cuda_libs(libs_dir: Path) -> bool:
    """Bundle CUDA libraries (cudart, nvjpeg)."""
    cuda_lib_path = get_cuda_lib_path()
    if not cuda_lib_path:
        print("Warning: Could not find CUDA library path")
        return False
    
    print(f"Using CUDA libraries from: {cuda_lib_path}")
    
    # Libraries to bundle
    required_libs = [
        "libcudart.so",
        "libnvjpeg.so",
    ]
    
    bundled_libs = []
    for lib_name in required_libs:
        lib_file = find_library(lib_name, [cuda_lib_path])
        if lib_file:
            dest = libs_dir / lib_file.name
            print(f"Bundling: {lib_file} -> {dest.name}")
            shutil.copy2(lib_file, dest)
            bundled_libs.append(dest)

            # Also create the soname symlink if needed
            soname = lib_name.replace(".so", ".so.12")
            symlink_dest = libs_dir / soname
            if not symlink_dest.exists():
                symlink_dest.symlink_to(dest.name)
        else:
            print(f"Warning: Could not find {lib_name}")
    
    return len(bundled_libs) > 0


def bundle_wheel(wheel_path: str, output_dir: str = None, include_cuda: bool = True) -> str:
    """
    Bundle libraries into a wheel.

    Args:
        wheel_path: Path to the input wheel file
        output_dir: Output directory for the bundled wheel
        include_cuda: Whether to include CUDA libraries

    Returns:
        Path to the bundled wheel
    """
    wheel_path = Path(wheel_path)
    if output_dir is None:
        output_dir = wheel_path.parent
    output_dir = Path(output_dir)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        extract_dir = tmpdir / "wheel"

        # Extract wheel
        print(f"Extracting wheel: {wheel_path}")
        with ZipFile(wheel_path, "r") as zf:
            zf.extractall(extract_dir)

        # Create libs directory
        libs_dir = extract_dir / "torchjpeg_libs"
        libs_dir.mkdir(exist_ok=True)

        # Bundle libjpeg-turbo
        has_turbojpeg = bundle_turbojpeg(libs_dir)
        
        # Bundle CUDA libraries if requested and extension exists
        has_cuda = False
        if include_cuda:
            # Check if CUDA extension exists in the wheel
            cuda_ext_exists = any(extract_dir.glob("_torchjpeg_cuda*.so"))
            if cuda_ext_exists:
                has_cuda = bundle_cuda_libs(libs_dir)
                
                # Patch RPATH for the CUDA extension
                for ext_file in extract_dir.glob("_torchjpeg_cuda*.so"):
                    print(f"Patching RPATH for: {ext_file.name}")
                    patch_rpath(ext_file, "$ORIGIN/torchjpeg_libs:$ORIGIN")
            else:
                print("Note: CUDA extension not found in wheel, skipping CUDA library bundling")

        # Patch RPATH for bundled libraries on Linux
        if platform.system() == "Linux":
            for lib_file in libs_dir.glob("*.so*"):
                if not lib_file.is_symlink():
                    patch_rpath(lib_file, "$ORIGIN")

        # Get platform tag for bundled wheel
        platform_tag = get_platform_tag()
        print(f"Platform tag: {platform_tag}")

        # Update WHEEL metadata file with correct platform tag
        wheel_files = list(extract_dir.glob("*.dist-info/WHEEL"))
        if wheel_files:
            wheel_file = wheel_files[0]
            with open(wheel_file, "r") as f:
                wheel_content = f.read()
            
            # Replace the Tag line(s) with the correct platform
            wheel_content = re.sub(
                r"Tag: (py\d+|cp\d+)-(\w+)-\w+",
                rf"Tag: \1-\2-{platform_tag}",
                wheel_content
            )
            
            with open(wheel_file, "w") as f:
                f.write(wheel_content)
            print(f"Updated WHEEL metadata with platform tag")

        # Update RECORD file
        record_files = list(extract_dir.glob("*.dist-info/RECORD"))
        if record_files:
            record_file = record_files[0]
            with open(record_file, "a") as f:
                for lib_file in libs_dir.iterdir():
                    rel_path = lib_file.relative_to(extract_dir)
                    f.write(f"{rel_path},,\n")

        # Determine output wheel name with correct platform tag
        output_wheel = rename_wheel_with_platform(wheel_path, platform_tag)
        output_wheel = output_dir / output_wheel.name

        print(f"Creating bundled wheel: {output_wheel}")
        with ZipFile(output_wheel, "w") as zf:
            for file_path in extract_dir.rglob("*"):
                if file_path.is_file() or file_path.is_symlink():
                    arcname = file_path.relative_to(extract_dir)
                    zf.write(file_path, arcname)

        # Remove the original any-platform wheel if it exists and is different
        original_any_wheel = output_dir / wheel_path.name
        if original_any_wheel.exists() and original_any_wheel != output_wheel:
            original_any_wheel.unlink()
            print(f"Removed original wheel: {wheel_path.name}")

        # Summary
        print(f"\nBundled libraries summary:")
        print(f"  - libjpeg-turbo (CPU backend): {'Yes' if has_turbojpeg else 'No'}")
        print(f"  - CUDA (GPU backend): {'Yes' if has_cuda else 'No'}")

        return str(output_wheel)


def main():
    parser = argparse.ArgumentParser(
        description="Bundle libraries into TorchJPEG wheel"
    )
    parser.add_argument(
        "wheel",
        help="Path to the wheel file to bundle",
    )
    parser.add_argument(
        "-o", "--output-dir",
        help="Output directory for the bundled wheel",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="Don't bundle CUDA libraries (CPU-only wheel)",
    )
    args = parser.parse_args()

    try:
        output = bundle_wheel(args.wheel, args.output_dir, include_cuda=not args.no_cuda)
        print(f"\nBundled wheel created: {output}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

