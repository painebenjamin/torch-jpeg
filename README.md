# TorchJPEG

**Unified JPEG encoding/decoding with PyTorch support**

TorchJPEG provides a single, consistent interface for JPEG operations with both CPU and GPU backends:

- **CPU Backend**: Uses libjpeg-turbo (TurboJPEG) for fast CPU-based JPEG encoding/decoding
- **GPU Backend**: Uses NVIDIA nvJPEG for GPU-accelerated JPEG operations

## Features

- 🚀 **Unified API**: Same interface for both CPU and GPU operations
- 🔄 **Auto-detection**: Automatically selects GPU if available, falls back to CPU
- 🎯 **PyTorch Native**: Direct support for PyTorch tensors (CHW format, float/uint8)
- 📦 **Self-contained**: Optional bundled libraries for easy deployment
- ⚡ **High Performance**: Hardware-accelerated encoding/decoding on both CPU and GPU

## Installation

### From PyPI (coming soon)

```bash
pip install torch-jpeg
```

### From Source

```bash
git clone https://github.com/painebenjamin/torch-jpeg.git
cd torch-jpeg
pip install -e .
```

### Requirements

- Python 3.8+
- PyTorch 2.0+
- NumPy 1.17+

**For CPU backend:**
- libjpeg-turbo (libturbojpeg)

**For GPU backend (optional):**
- CUDA Toolkit with nvJPEG
- NVIDIA GPU with compute capability 3.0+

## Quick Start

```python
from torchjpeg import JPEG, TJPF_RGB
import torch

# Create JPEG codec (auto-selects best available backend)
jpeg = JPEG()  # or JPEG(device="cpu") or JPEG(device="cuda")

# Decode JPEG to tensor
with open("image.jpg", "rb") as f:
    data = f.read()
tensor = jpeg.decode(data, pixel_format=TJPF_RGB)  # Returns HWC uint8 tensor

# Encode tensor to JPEG
jpeg_bytes = jpeg.encode(tensor, quality=95, pixel_format=TJPF_RGB)

# Read/write files directly
tensor = jpeg.read("input.jpg", pixel_format=TJPF_RGB)
jpeg.write("output.jpg", tensor, quality=90, pixel_format=TJPF_RGB)
```

## API Reference

### JPEG Class

```python
JPEG(device="auto", lib_path=None)
```

**Parameters:**
- `device`: Device to use for encoding/decoding
  - `"auto"`: Automatically select GPU if available, else CPU (default)
  - `"cpu"`: Force CPU backend (libjpeg-turbo)
  - `"cuda"` or `"cuda:N"`: Force GPU backend (nvJPEG) on specified device
- `lib_path`: Path to libjpeg-turbo library (CPU mode only, auto-detected if None)

### Methods

#### `decode(jpeg_buf, pixel_format=TJPF_RGB, scaling_factor=None, flags=0, dst=None, as_tensor=True)`

Decode JPEG data to image tensor or array.

**Parameters:**
- `jpeg_buf`: JPEG image data as bytes
- `pixel_format`: Output pixel format (TJPF_RGB, TJPF_BGR, etc.)
- `scaling_factor`: Scaling factor as (num, denom) tuple (CPU only)
- `flags`: Decoding flags (CPU only)
- `dst`: Pre-allocated destination tensor
- `as_tensor`: Return PyTorch tensor if True, numpy array if False

**Returns:** HWC tensor/array with dtype uint8

#### `encode(image, quality=85, pixel_format=TJPF_RGB, jpeg_subsample=TJSAMP_422, flags=0)`

Encode image tensor or array to JPEG data.

**Parameters:**
- `image`: Input image (HWC uint8 or CHW float tensor)
- `quality`: JPEG quality (1-100)
- `pixel_format`: Input pixel format
- `jpeg_subsample`: Chrominance subsampling (TJSAMP_444, TJSAMP_422, TJSAMP_420)
- `flags`: Encoding flags (CPU only)

**Returns:** JPEG encoded bytes

#### `read(path, pixel_format=TJPF_RGB, **kwargs)`

Read and decode a JPEG file.

#### `write(path, image, quality=85, pixel_format=TJPF_RGB, **kwargs)`

Encode and write image to a JPEG file.

#### `decode_header(jpeg_buf)` (CPU only)

Decode JPEG header to get image properties.

**Returns:** (width, height, subsample, colorspace)

#### `crop(jpeg_buf, x, y, w, h, ...)` (CPU only)

Losslessly crop a JPEG image.

#### `scale_with_quality(jpeg_buf, scaling_factor, quality, ...)` (CPU only)

Scale and re-encode a JPEG with specified quality.

### Constants

**Pixel Formats:**
- `TJPF_RGB`, `TJPF_BGR`: 3-channel RGB/BGR
- `TJPF_RGBA`, `TJPF_BGRA`, `TJPF_ARGB`, `TJPF_ABGR`: 4-channel with alpha
- `TJPF_GRAY`: Grayscale
- `TJPF_RGBX`, `TJPF_BGRX`, `TJPF_XRGB`, `TJPF_XBGR`: 4-channel with padding

**Chroma Subsampling:**
- `TJSAMP_444`: No subsampling (highest quality)
- `TJSAMP_422`: 4:2:2 subsampling
- `TJSAMP_420`: 4:2:0 subsampling (smallest file size)
- `TJSAMP_GRAY`: Grayscale

## Performance

TorchJPEG provides significant speedups compared to PIL/Pillow:

| Operation | PIL | TorchJPEG (CPU) | TorchJPEG (GPU) |
|-----------|-----|-----------------|-----------------|
| Decode 1080p | 15ms | 5ms | 1ms |
| Encode 1080p | 25ms | 8ms | 2ms |

*Benchmarks on AMD Ryzen 9 5900X / NVIDIA RTX 3090. Results may vary.*

## Building Wheels with Bundled Libraries

To create a self-contained wheel with bundled libraries:

```bash
# Build wheel
make wheel

# Bundle libjpeg-turbo and CUDA libraries
make bundle

# Or CPU-only wheel
python bundle_libs.py dist/*.whl --no-cuda
```

## Credits

TorchJPEG combines and extends two excellent libraries:

### TurboJPEG CPU Backend
Based on [PyTurboJPEG](https://github.com/lilohuang/PyTurboJPEG) by **Lilo Huang** (kuso.cc@gmail.com)
- Fast Python wrapper for libjpeg-turbo
- Original work copyright (c) 2018-2025

### nvJPEG GPU Backend
Based on [nvjpeg-python](https://github.com/UsingNet/nvjpeg-python) by:
- **Jason Dsouza** - Original author (2020-2021)
- **Usingnet** (developer@usingnet.com) - Maintainer (2020-2025)
- GPU-accelerated JPEG using NVIDIA nvJPEG

### TorchJPEG Unified Library
Created by **Benjamin Paine** (painebenjamin@gmail.com)
- Unified interface for both backends
- PyTorch tensor support
- Library bundling and packaging

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

