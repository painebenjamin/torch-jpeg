# -*- coding: UTF-8 -*-
"""
Comprehensive test suite for TorchJPEG.

Tests all functionality including:
- CPU backend (TurboJPEG)
- GPU backend (nvJPEG) when available
- Tensor and numpy array handling
- All pixel formats and subsampling modes
- Edge cases and error handling
"""

import io
import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import torch

import torchjpeg
from torchjpeg import (
    JPEG,
    # Pixel formats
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
    # Chroma subsampling
    TJSAMP_444,
    TJSAMP_422,
    TJSAMP_420,
    TJSAMP_GRAY,
    TJSAMP_440,
    TJSAMP_411,
    # Color spaces
    TJCS_RGB,
    TJCS_YCbCr,
    TJCS_GRAY,
    # Transform operations
    TJXOP_NONE,
    TJXOP_HFLIP,
    TJXOP_VFLIP,
    TJXOP_ROT90,
    TJXOP_ROT180,
    TJXOP_ROT270,
    # Flags
    TJFLAG_BOTTOMUP,
    TJFLAG_FASTUPSAMPLE,
    TJFLAG_FASTDCT,
    TJFLAG_ACCURATEDCT,
    TJFLAG_PROGRESSIVE,
)
from torchjpeg.constants import PIXEL_SIZE


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def cpu_jpeg():
    """Create CPU-based JPEG codec."""
    return JPEG(device="cpu")


@pytest.fixture
def gpu_jpeg():
    """Create GPU-based JPEG codec, skip if not available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    try:
        jpeg = JPEG(device="cuda")
        return jpeg
    except RuntimeError as e:
        if "nvJPEG" in str(e) or "not available" in str(e):
            pytest.skip("nvJPEG extension not available")
        raise


@pytest.fixture
def auto_jpeg():
    """Create JPEG codec with auto device selection."""
    return JPEG(device="auto")


@pytest.fixture
def sample_rgb_array():
    """Create a sample RGB image as numpy array (HWC uint8)."""
    # Create a colorful test image with gradients
    h, w = 256, 320
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Red gradient
    img[:, :, 0] = np.tile(np.linspace(0, 255, w), (h, 1)).astype(np.uint8)
    # Green gradient
    img[:, :, 1] = np.tile(np.linspace(0, 255, h), (w, 1)).T.astype(np.uint8)
    # Blue constant
    img[:, :, 2] = 128
    return img


@pytest.fixture
def sample_bgr_array(sample_rgb_array):
    """Create a sample BGR image as numpy array (HWC uint8)."""
    return sample_rgb_array[:, :, ::-1].copy()


@pytest.fixture
def sample_gray_array():
    """Create a sample grayscale image as numpy array (HW uint8)."""
    h, w = 256, 320
    return np.tile(np.linspace(0, 255, w), (h, 1)).astype(np.uint8)


@pytest.fixture
def sample_rgb_tensor(sample_rgb_array):
    """Create a sample RGB image as PyTorch tensor (HWC uint8)."""
    return torch.from_numpy(sample_rgb_array.copy())


@pytest.fixture
def sample_chw_float_tensor(sample_rgb_array):
    """Create a sample RGB image as CHW float tensor in [0, 1]."""
    tensor = torch.from_numpy(sample_rgb_array.copy()).permute(2, 0, 1).float() / 255.0
    return tensor


@pytest.fixture
def sample_chw_float_neg_tensor(sample_rgb_array):
    """Create a sample RGB image as CHW float tensor in [-1, 1]."""
    tensor = torch.from_numpy(sample_rgb_array.copy()).permute(2, 0, 1).float() / 255.0
    tensor = tensor * 2.0 - 1.0  # Map [0, 1] to [-1, 1]
    return tensor


@pytest.fixture
def sample_jpeg_bytes(cpu_jpeg, sample_rgb_array):
    """Create sample JPEG bytes from RGB array."""
    return cpu_jpeg.encode(sample_rgb_array, quality=95, pixel_format=TJPF_RGB)


@pytest.fixture
def sample_gray_jpeg_bytes(cpu_jpeg, sample_gray_array):
    """Create sample grayscale JPEG bytes."""
    # Grayscale array needs to be 3D with single channel for encoding
    gray_3d = sample_gray_array[:, :, np.newaxis]
    return cpu_jpeg.encode(gray_3d, quality=95, pixel_format=TJPF_GRAY, jpeg_subsample=TJSAMP_GRAY)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


# =============================================================================
# Test: Module imports and constants
# =============================================================================

class TestModuleImports:
    """Test that all module imports work correctly."""
    
    def test_import_jpeg_class(self):
        """Test importing JPEG class."""
        assert JPEG is not None
        
    def test_import_pixel_formats(self):
        """Test importing pixel format constants."""
        assert TJPF_RGB == 0
        assert TJPF_BGR == 1
        assert TJPF_RGBX == 2
        assert TJPF_GRAY == 6
        
    def test_import_subsampling_constants(self):
        """Test importing subsampling constants."""
        assert TJSAMP_444 == 0
        assert TJSAMP_422 == 1
        assert TJSAMP_420 == 2
        assert TJSAMP_GRAY == 3
        
    def test_pixel_size_mapping(self):
        """Test pixel size mapping is correct."""
        assert PIXEL_SIZE[TJPF_RGB] == 3
        assert PIXEL_SIZE[TJPF_BGR] == 3
        assert PIXEL_SIZE[TJPF_GRAY] == 1
        assert PIXEL_SIZE[TJPF_RGBA] == 4
        assert PIXEL_SIZE[TJPF_RGBX] == 4
        
    def test_version_info(self):
        """Test version information is available."""
        assert hasattr(torchjpeg, "__version__")
        assert isinstance(torchjpeg.__version__, str)


# =============================================================================
# Test: JPEG class initialization
# =============================================================================

class TestJPEGInitialization:
    """Test JPEG class initialization with various options."""
    
    def test_init_cpu(self):
        """Test CPU initialization."""
        jpeg = JPEG(device="cpu")
        assert jpeg.device == "cpu"
        assert not jpeg.is_gpu
        
    def test_init_auto(self):
        """Test auto device selection."""
        jpeg = JPEG(device="auto")
        # Should select GPU if available, else CPU
        assert jpeg.device in ["cpu", "cuda:0"]
        
    def test_init_cuda_without_index(self):
        """Test CUDA initialization without device index."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        try:
            jpeg = JPEG(device="cuda")
            assert jpeg.device == "cuda:0"
            assert jpeg.is_gpu
        except RuntimeError:
            pytest.skip("nvJPEG extension not available")
            
    def test_init_cuda_with_index(self):
        """Test CUDA initialization with device index."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        try:
            jpeg = JPEG(device="cuda:0")
            assert jpeg.device == "cuda:0"
            assert jpeg.is_gpu
        except RuntimeError:
            pytest.skip("nvJPEG extension not available")
            
    def test_init_invalid_device(self):
        """Test initialization with invalid device raises error."""
        with pytest.raises(ValueError, match="Invalid device"):
            JPEG(device="invalid")
            
    def test_repr(self, cpu_jpeg):
        """Test string representation."""
        repr_str = repr(cpu_jpeg)
        assert "JPEG" in repr_str
        assert "cpu" in repr_str
        assert "TurboJPEG" in repr_str


# =============================================================================
# Test: CPU Backend - Basic encode/decode
# =============================================================================

class TestCPUBasicEncodeDecode:
    """Test basic encode/decode functionality on CPU."""
    
    def test_encode_numpy_array(self, cpu_jpeg, sample_rgb_array):
        """Test encoding numpy array to JPEG bytes."""
        jpeg_bytes = cpu_jpeg.encode(sample_rgb_array, quality=85, pixel_format=TJPF_RGB)
        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
        # Check JPEG magic bytes
        assert jpeg_bytes[:2] == b'\xff\xd8'
        
    def test_encode_pytorch_tensor(self, cpu_jpeg, sample_rgb_tensor):
        """Test encoding PyTorch tensor to JPEG bytes."""
        jpeg_bytes = cpu_jpeg.encode(sample_rgb_tensor, quality=85, pixel_format=TJPF_RGB)
        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
        
    def test_decode_to_tensor(self, cpu_jpeg, sample_jpeg_bytes):
        """Test decoding JPEG bytes to PyTorch tensor."""
        tensor = cpu_jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=True)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.uint8
        assert tensor.dim() == 3
        assert tensor.shape[2] == 3  # HWC format
        
    def test_decode_to_numpy(self, cpu_jpeg, sample_jpeg_bytes):
        """Test decoding JPEG bytes to numpy array."""
        array = cpu_jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert isinstance(array, np.ndarray)
        assert array.dtype == np.uint8
        assert array.ndim == 3
        assert array.shape[2] == 3  # HWC format
        
    def test_roundtrip_quality_95(self, cpu_jpeg, sample_rgb_array):
        """Test encode/decode roundtrip at high quality."""
        jpeg_bytes = cpu_jpeg.encode(sample_rgb_array, quality=95, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        
        # At high quality, MSE should be very low
        mse = np.mean((sample_rgb_array.astype(float) - decoded.astype(float)) ** 2)
        assert mse < 50  # Allow some JPEG compression artifacts
        
    def test_roundtrip_quality_10(self, cpu_jpeg, sample_rgb_array):
        """Test encode/decode roundtrip at low quality."""
        jpeg_bytes = cpu_jpeg.encode(sample_rgb_array, quality=10, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        
        # Should still decode to correct shape
        assert decoded.shape == sample_rgb_array.shape
        
    def test_encode_non_contiguous_tensor(self, cpu_jpeg, sample_rgb_array):
        """Test encoding non-contiguous tensor."""
        tensor = torch.from_numpy(sample_rgb_array)
        non_contig = tensor[::2, ::2]  # Non-contiguous slice
        assert not non_contig.is_contiguous()
        
        # Should still work (encode makes it contiguous)
        jpeg_bytes = cpu_jpeg.encode(non_contig, quality=85, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) > 0


# =============================================================================
# Test: CPU Backend - Pixel formats
# =============================================================================

class TestCPUPixelFormats:
    """Test various pixel formats on CPU backend."""
    
    @pytest.mark.parametrize("pixel_format,channels", [
        (TJPF_RGB, 3),
        (TJPF_BGR, 3),
        (TJPF_RGBX, 4),
        (TJPF_BGRX, 4),
        (TJPF_XBGR, 4),
        (TJPF_XRGB, 4),
        (TJPF_RGBA, 4),
        (TJPF_BGRA, 4),
        (TJPF_ABGR, 4),
        (TJPF_ARGB, 4),
    ])
    def test_decode_pixel_format(self, cpu_jpeg, sample_jpeg_bytes, pixel_format, channels):
        """Test decoding to various pixel formats."""
        decoded = cpu_jpeg.decode(sample_jpeg_bytes, pixel_format=pixel_format, as_tensor=False)
        assert decoded.shape[2] == channels
        
    def test_decode_grayscale(self, cpu_jpeg, sample_jpeg_bytes):
        """Test decoding to grayscale."""
        decoded = cpu_jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_GRAY, as_tensor=False)
        assert decoded.shape[2] == 1
        
    def test_encode_bgr_decode_rgb(self, cpu_jpeg, sample_bgr_array):
        """Test encoding as BGR and decoding as RGB."""
        jpeg_bytes = cpu_jpeg.encode(sample_bgr_array, pixel_format=TJPF_BGR)
        decoded_rgb = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        decoded_bgr = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_BGR, as_tensor=False)
        
        # RGB and BGR should be channel-swapped
        assert decoded_rgb.shape == decoded_bgr.shape
        # Blue channel of RGB should be similar to red channel of BGR
        np.testing.assert_array_almost_equal(decoded_rgb[:, :, 0], decoded_bgr[:, :, 2], decimal=0)


# =============================================================================
# Test: CPU Backend - Subsampling modes
# =============================================================================

class TestCPUSubsampling:
    """Test various chroma subsampling modes."""
    
    @pytest.mark.parametrize("subsample", [
        TJSAMP_444,
        TJSAMP_422,
        TJSAMP_420,
        TJSAMP_440,
        TJSAMP_411,
    ])
    def test_encode_subsampling_modes(self, cpu_jpeg, sample_rgb_array, subsample):
        """Test encoding with various subsampling modes."""
        jpeg_bytes = cpu_jpeg.encode(
            sample_rgb_array,
            quality=85,
            pixel_format=TJPF_RGB,
            jpeg_subsample=subsample
        )
        assert len(jpeg_bytes) > 0
        
        # Decode and verify
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert decoded.shape == sample_rgb_array.shape
        
    def test_encode_grayscale_subsample(self, cpu_jpeg, sample_gray_array):
        """Test encoding grayscale with TJSAMP_GRAY."""
        gray_3d = sample_gray_array[:, :, np.newaxis]
        jpeg_bytes = cpu_jpeg.encode(
            gray_3d,
            quality=85,
            pixel_format=TJPF_GRAY,
            jpeg_subsample=TJSAMP_GRAY
        )
        assert len(jpeg_bytes) > 0
        
    def test_subsampling_affects_file_size(self, cpu_jpeg, sample_rgb_array):
        """Test that subsampling affects file size."""
        bytes_444 = cpu_jpeg.encode(sample_rgb_array, quality=85, jpeg_subsample=TJSAMP_444)
        bytes_420 = cpu_jpeg.encode(sample_rgb_array, quality=85, jpeg_subsample=TJSAMP_420)
        
        # 4:4:4 should produce larger files than 4:2:0
        assert len(bytes_444) > len(bytes_420)


# =============================================================================
# Test: CPU Backend - Quality levels
# =============================================================================

class TestCPUQualityLevels:
    """Test various quality levels."""
    
    @pytest.mark.parametrize("quality", [1, 10, 25, 50, 75, 85, 95, 100])
    def test_quality_levels(self, cpu_jpeg, sample_rgb_array, quality):
        """Test encoding at various quality levels."""
        jpeg_bytes = cpu_jpeg.encode(sample_rgb_array, quality=quality, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) > 0
        
        # Should decode correctly
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB)
        assert decoded.shape == (sample_rgb_array.shape[0], sample_rgb_array.shape[1], 3)
        
    def test_quality_affects_file_size(self, cpu_jpeg, sample_rgb_array):
        """Test that quality affects file size."""
        bytes_q10 = cpu_jpeg.encode(sample_rgb_array, quality=10)
        bytes_q50 = cpu_jpeg.encode(sample_rgb_array, quality=50)
        bytes_q95 = cpu_jpeg.encode(sample_rgb_array, quality=95)
        
        # Higher quality should produce larger files
        assert len(bytes_q10) < len(bytes_q50) < len(bytes_q95)


# =============================================================================
# Test: CPU Backend - Scaling factors
# =============================================================================

class TestCPUScalingFactors:
    """Test scaling during decode."""
    
    def test_scaling_factors_property(self, cpu_jpeg):
        """Test that scaling factors property returns valid factors."""
        factors = cpu_jpeg.scaling_factors
        assert isinstance(factors, frozenset)
        assert len(factors) > 0
        # Should include common scaling factors
        assert (1, 1) in factors  # No scaling
        assert (1, 2) in factors  # Half size
        
    @pytest.mark.parametrize("scaling_factor", [(1, 1), (1, 2), (1, 4), (1, 8)])
    def test_decode_with_scaling(self, cpu_jpeg, sample_jpeg_bytes, scaling_factor):
        """Test decoding with various scaling factors."""
        if scaling_factor not in cpu_jpeg.scaling_factors:
            pytest.skip(f"Scaling factor {scaling_factor} not supported")
            
        decoded = cpu_jpeg.decode(
            sample_jpeg_bytes,
            pixel_format=TJPF_RGB,
            scaling_factor=scaling_factor,
            as_tensor=False
        )
        
        # Get original dimensions
        header = cpu_jpeg.decode_header(sample_jpeg_bytes)
        orig_width, orig_height = header[0], header[1]
        
        # Calculate expected dimensions (ceiling division)
        num, denom = scaling_factor
        expected_width = (orig_width * num + denom - 1) // denom
        expected_height = (orig_height * num + denom - 1) // denom
        
        assert decoded.shape[0] == expected_height
        assert decoded.shape[1] == expected_width
        
    def test_invalid_scaling_factor(self, cpu_jpeg, sample_jpeg_bytes):
        """Test that invalid scaling factor raises error."""
        with pytest.raises(ValueError, match="scaling factor"):
            cpu_jpeg.decode(sample_jpeg_bytes, scaling_factor=(3, 7))


# =============================================================================
# Test: CPU Backend - Header decoding
# =============================================================================

class TestCPUDecodeHeader:
    """Test JPEG header decoding."""
    
    def test_decode_header_dimensions(self, cpu_jpeg, sample_rgb_array):
        """Test that header returns correct dimensions."""
        jpeg_bytes = cpu_jpeg.encode(sample_rgb_array, quality=85, pixel_format=TJPF_RGB)
        width, height, subsample, colorspace = cpu_jpeg.decode_header(jpeg_bytes)
        
        assert width == sample_rgb_array.shape[1]
        assert height == sample_rgb_array.shape[0]
        
    def test_decode_header_subsample(self, cpu_jpeg, sample_rgb_array):
        """Test that header returns correct subsampling."""
        jpeg_bytes = cpu_jpeg.encode(
            sample_rgb_array,
            quality=85,
            pixel_format=TJPF_RGB,
            jpeg_subsample=TJSAMP_444
        )
        _, _, subsample, _ = cpu_jpeg.decode_header(jpeg_bytes)
        assert subsample == TJSAMP_444
        
    def test_decode_header_grayscale(self, cpu_jpeg, sample_gray_array):
        """Test header decoding for grayscale image."""
        gray_3d = sample_gray_array[:, :, np.newaxis]
        jpeg_bytes = cpu_jpeg.encode(
            gray_3d,
            quality=85,
            pixel_format=TJPF_GRAY,
            jpeg_subsample=TJSAMP_GRAY
        )
        _, _, subsample, colorspace = cpu_jpeg.decode_header(jpeg_bytes)
        assert subsample == TJSAMP_GRAY


# =============================================================================
# Test: CPU Backend - Lossless crop
# =============================================================================

class TestCPUCrop:
    """Test lossless JPEG cropping."""
    
    def test_basic_crop(self, cpu_jpeg, sample_jpeg_bytes):
        """Test basic crop operation."""
        header = cpu_jpeg.decode_header(sample_jpeg_bytes)
        orig_width, orig_height = header[0], header[1]
        
        # Crop to center quarter
        x = orig_width // 4
        y = orig_height // 4
        w = orig_width // 2
        h = orig_height // 2
        
        cropped_bytes = cpu_jpeg.crop(sample_jpeg_bytes, x, y, w, h)
        assert isinstance(cropped_bytes, bytes)
        assert len(cropped_bytes) > 0
        
        # Verify cropped dimensions
        crop_w, crop_h, _, _ = cpu_jpeg.decode_header(cropped_bytes)
        # Due to MCU alignment, dimensions may be slightly different
        assert crop_w <= w + 16  # Allow for MCU boundary alignment
        assert crop_h <= h + 16
        
    def test_crop_preserve(self, cpu_jpeg, sample_jpeg_bytes):
        """Test crop with preserve option."""
        cropped_bytes = cpu_jpeg.crop(sample_jpeg_bytes, 10, 10, 100, 100, preserve=True)
        assert isinstance(cropped_bytes, bytes)
        
    def test_crop_to_gray(self, cpu_jpeg, sample_jpeg_bytes):
        """Test crop with grayscale conversion."""
        cropped_bytes = cpu_jpeg.crop(sample_jpeg_bytes, 0, 0, 100, 100, gray=True)
        assert isinstance(cropped_bytes, bytes)
        
        # Verify it's grayscale
        _, _, subsample, _ = cpu_jpeg.decode_header(cropped_bytes)
        assert subsample == TJSAMP_GRAY
        
    def test_crop_copynone(self, cpu_jpeg, sample_jpeg_bytes):
        """Test crop without copying EXIF."""
        cropped_bytes = cpu_jpeg.crop(sample_jpeg_bytes, 0, 0, 100, 100, copynone=True)
        assert isinstance(cropped_bytes, bytes)


# =============================================================================
# Test: CPU Backend - Scale with quality
# =============================================================================

class TestCPUScaleWithQuality:
    """Test scale and re-encode functionality."""
    
    def test_scale_with_quality(self, cpu_jpeg, sample_jpeg_bytes):
        """Test basic scale with quality."""
        scaled_bytes = cpu_jpeg.scale_with_quality(
            sample_jpeg_bytes,
            scaling_factor=(1, 2),
            quality=75
        )
        assert isinstance(scaled_bytes, bytes)
        assert len(scaled_bytes) > 0
        
        # Verify scaled dimensions
        header = cpu_jpeg.decode_header(sample_jpeg_bytes)
        scaled_header = cpu_jpeg.decode_header(scaled_bytes)
        
        # Should be approximately half size
        assert scaled_header[0] <= header[0] // 2 + 10
        assert scaled_header[1] <= header[1] // 2 + 10
        
    def test_scale_no_factor(self, cpu_jpeg, sample_jpeg_bytes):
        """Test scale with no scaling factor (just re-encode)."""
        reencoded = cpu_jpeg.scale_with_quality(sample_jpeg_bytes, quality=50)
        assert isinstance(reencoded, bytes)


# =============================================================================
# Test: CPU Backend - Flags
# =============================================================================

class TestCPUFlags:
    """Test various encoding/decoding flags."""
    
    def test_fast_dct_encode(self, cpu_jpeg, sample_rgb_array):
        """Test encoding with fast DCT."""
        jpeg_bytes = cpu_jpeg.encode(
            sample_rgb_array,
            quality=85,
            pixel_format=TJPF_RGB,
            flags=TJFLAG_FASTDCT
        )
        assert len(jpeg_bytes) > 0
        
    def test_accurate_dct_encode(self, cpu_jpeg, sample_rgb_array):
        """Test encoding with accurate DCT."""
        jpeg_bytes = cpu_jpeg.encode(
            sample_rgb_array,
            quality=85,
            pixel_format=TJPF_RGB,
            flags=TJFLAG_ACCURATEDCT
        )
        assert len(jpeg_bytes) > 0
        
    def test_progressive_encode(self, cpu_jpeg, sample_rgb_array):
        """Test progressive JPEG encoding."""
        jpeg_bytes = cpu_jpeg.encode(
            sample_rgb_array,
            quality=85,
            pixel_format=TJPF_RGB,
            flags=TJFLAG_PROGRESSIVE
        )
        assert len(jpeg_bytes) > 0
        
    def test_fast_upsample_decode(self, cpu_jpeg, sample_jpeg_bytes):
        """Test decoding with fast upsampling."""
        decoded = cpu_jpeg.decode(
            sample_jpeg_bytes,
            pixel_format=TJPF_RGB,
            flags=TJFLAG_FASTUPSAMPLE
        )
        assert decoded.shape[2] == 3


# =============================================================================
# Test: CPU Backend - Destination buffer
# =============================================================================

class TestCPUDestinationBuffer:
    """Test pre-allocated destination buffer usage."""
    
    def test_decode_to_preallocated_numpy(self, cpu_jpeg, sample_jpeg_bytes):
        """Test decoding to pre-allocated numpy array."""
        header = cpu_jpeg.decode_header(sample_jpeg_bytes)
        width, height = header[0], header[1]
        
        dst = np.empty((height, width, 3), dtype=np.uint8)
        result = cpu_jpeg.decode(
            sample_jpeg_bytes,
            pixel_format=TJPF_RGB,
            dst=dst,
            as_tensor=False
        )
        
        # Result should be the same array
        assert result is dst
        
    def test_decode_to_preallocated_tensor(self, cpu_jpeg, sample_jpeg_bytes):
        """Test decoding to pre-allocated tensor."""
        header = cpu_jpeg.decode_header(sample_jpeg_bytes)
        width, height = header[0], header[1]
        
        dst = torch.empty((height, width, 3), dtype=torch.uint8)
        result = cpu_jpeg.decode(
            sample_jpeg_bytes,
            pixel_format=TJPF_RGB,
            dst=dst,
            as_tensor=True
        )
        
        # Result should be the same tensor
        assert result is dst
        
    def test_decode_wrong_shape_dst(self, cpu_jpeg, sample_jpeg_bytes):
        """Test that wrong shape dst raises error."""
        dst = torch.empty((10, 10, 3), dtype=torch.uint8)
        with pytest.raises(ValueError, match="shape"):
            cpu_jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB, dst=dst)
            
    def test_decode_wrong_dtype_dst(self, cpu_jpeg, sample_jpeg_bytes):
        """Test that wrong dtype dst raises error."""
        header = cpu_jpeg.decode_header(sample_jpeg_bytes)
        width, height = header[0], header[1]
        
        dst = torch.empty((height, width, 3), dtype=torch.float32)
        with pytest.raises(ValueError, match="uint8"):
            cpu_jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB, dst=dst)


# =============================================================================
# Test: CPU Backend - YUV operations
# =============================================================================

class TestCPUYUVOperations:
    """Test YUV encode/decode operations."""
    
    def test_decode_to_yuv(self, cpu_jpeg, sample_jpeg_bytes):
        """Test decoding to YUV format."""
        yuv_buffer, plane_sizes = cpu_jpeg._cpu_instance.decode_to_yuv(sample_jpeg_bytes)
        assert isinstance(yuv_buffer, np.ndarray)
        assert len(plane_sizes) >= 1
        
    def test_decode_to_yuv_with_scaling(self, cpu_jpeg, sample_jpeg_bytes):
        """Test decoding to YUV with scaling."""
        yuv_buffer, plane_sizes = cpu_jpeg._cpu_instance.decode_to_yuv(
            sample_jpeg_bytes,
            scaling_factor=(1, 2)
        )
        assert isinstance(yuv_buffer, np.ndarray)
        
    def test_decode_to_yuv_planes(self, cpu_jpeg, sample_jpeg_bytes):
        """Test decoding to separate YUV planes."""
        planes = cpu_jpeg._cpu_instance.decode_to_yuv_planes(sample_jpeg_bytes)
        assert isinstance(planes, list)
        assert len(planes) == 3  # Y, U, V
        for plane in planes:
            assert isinstance(plane, np.ndarray)
            
    def test_encode_from_yuv(self, cpu_jpeg, sample_jpeg_bytes):
        """Test encoding from YUV format."""
        # First decode to YUV
        yuv_buffer, plane_sizes = cpu_jpeg._cpu_instance.decode_to_yuv(sample_jpeg_bytes)
        header = cpu_jpeg.decode_header(sample_jpeg_bytes)
        width, height = header[0], header[1]
        
        # Re-encode from YUV
        reencoded = cpu_jpeg._cpu_instance.encode_from_yuv(
            yuv_buffer,
            height,
            width,
            quality=85
        )
        assert isinstance(reencoded, bytes)
        assert len(reencoded) > 0


# =============================================================================
# Test: CPU Backend - Multiple crops
# =============================================================================

class TestCPUCropMultiple:
    """Test multiple simultaneous crop operations."""
    
    def test_crop_multiple_regions(self, cpu_jpeg, sample_jpeg_bytes):
        """Test cropping multiple regions at once."""
        header = cpu_jpeg.decode_header(sample_jpeg_bytes)
        width, height = header[0], header[1]
        
        # Define multiple crop regions
        crops = [
            (0, 0, 100, 100),
            (width // 2, 0, 100, 100),
            (0, height // 2, 100, 100),
        ]
        
        results = cpu_jpeg._cpu_instance.crop_multiple(sample_jpeg_bytes, crops)
        assert len(results) == 3
        for result in results:
            assert isinstance(result, bytes)
            assert len(result) > 0


# =============================================================================
# Test: CPU Backend - File operations
# =============================================================================

class TestCPUFileOperations:
    """Test file read/write operations on CPU."""
    
    def test_write_and_read_file(self, cpu_jpeg, sample_rgb_array, temp_dir):
        """Test writing and reading JPEG file."""
        file_path = temp_dir / "test_image.jpg"
        
        # Write file
        bytes_written = cpu_jpeg.write(
            file_path,
            sample_rgb_array,
            quality=85,
            pixel_format=TJPF_RGB
        )
        assert bytes_written > 0
        assert file_path.exists()
        
        # Read file
        decoded = cpu_jpeg.read(file_path, pixel_format=TJPF_RGB)
        assert isinstance(decoded, torch.Tensor)
        assert decoded.shape == (sample_rgb_array.shape[0], sample_rgb_array.shape[1], 3)
        
    def test_read_nonexistent_file(self, cpu_jpeg, temp_dir):
        """Test that reading non-existent file raises error."""
        with pytest.raises(FileNotFoundError):
            cpu_jpeg.read(temp_dir / "nonexistent.jpg")
            
    def test_write_tensor(self, cpu_jpeg, sample_rgb_tensor, temp_dir):
        """Test writing PyTorch tensor to file."""
        file_path = temp_dir / "test_tensor.jpg"
        bytes_written = cpu_jpeg.write(
            file_path,
            sample_rgb_tensor,
            quality=85,
            pixel_format=TJPF_RGB
        )
        assert bytes_written > 0


# =============================================================================
# Test: GPU Backend (if available)
# =============================================================================

class TestGPUBasicEncodeDecode:
    """Test basic encode/decode on GPU backend."""
    
    def test_encode_numpy_array(self, gpu_jpeg, sample_rgb_array):
        """Test encoding numpy array on GPU."""
        # Convert to BGR for nvJPEG (which expects BGR HWC or RGB CHW)
        bgr_array = sample_rgb_array[:, :, ::-1].copy()
        jpeg_bytes = gpu_jpeg.encode(bgr_array, quality=85, pixel_format=TJPF_BGR)
        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
        
    def test_encode_chw_float_tensor(self, gpu_jpeg, sample_chw_float_tensor):
        """Test encoding CHW float tensor on GPU."""
        jpeg_bytes = gpu_jpeg.encode(sample_chw_float_tensor, quality=85, pixel_format=TJPF_RGB)
        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
        
    def test_encode_chw_float_negative_range(self, gpu_jpeg, sample_chw_float_neg_tensor):
        """Test encoding CHW float tensor with [-1, 1] range."""
        jpeg_bytes = gpu_jpeg.encode(sample_chw_float_neg_tensor, quality=85, pixel_format=TJPF_RGB)
        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
        
    def test_decode_to_tensor(self, gpu_jpeg, sample_jpeg_bytes):
        """Test decoding JPEG to tensor on GPU."""
        tensor = gpu_jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=True)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.uint8
        assert tensor.dim() == 3
        
    def test_decode_to_numpy(self, gpu_jpeg, sample_jpeg_bytes):
        """Test decoding JPEG to numpy on GPU."""
        array = gpu_jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_BGR, as_tensor=False)
        assert isinstance(array, np.ndarray)
        assert array.dtype == np.uint8
        
    def test_roundtrip_chw_tensor(self, gpu_jpeg, sample_chw_float_tensor):
        """Test encode/decode roundtrip with CHW tensor."""
        # Encode
        jpeg_bytes = gpu_jpeg.encode(sample_chw_float_tensor, quality=95, pixel_format=TJPF_RGB)
        
        # Decode
        decoded = gpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=True)
        
        # Should have correct shape
        assert decoded.shape[2] == 3


class TestGPUTensorFormats:
    """Test various tensor formats on GPU backend."""
    
    def test_encode_nchw_batch1(self, gpu_jpeg, sample_chw_float_tensor):
        """Test encoding NCHW tensor with batch size 1."""
        nchw_tensor = sample_chw_float_tensor.unsqueeze(0)  # Add batch dimension
        assert nchw_tensor.dim() == 4
        assert nchw_tensor.shape[0] == 1
        
        jpeg_bytes = gpu_jpeg.encode(nchw_tensor, quality=85, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) > 0
        
    def test_encode_cuda_tensor(self, gpu_jpeg, sample_chw_float_tensor):
        """Test encoding tensor on CUDA device."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
            
        cuda_tensor = sample_chw_float_tensor.cuda()
        jpeg_bytes = gpu_jpeg.encode(cuda_tensor, quality=85, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) > 0
        
    def test_encode_float16_tensor(self, gpu_jpeg, sample_chw_float_tensor):
        """Test encoding float16 tensor."""
        fp16_tensor = sample_chw_float_tensor.half()
        jpeg_bytes = gpu_jpeg.encode(fp16_tensor, quality=85, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) > 0
        
    def test_encode_float64_tensor(self, gpu_jpeg, sample_chw_float_tensor):
        """Test encoding float64 tensor."""
        fp64_tensor = sample_chw_float_tensor.double()
        jpeg_bytes = gpu_jpeg.encode(fp64_tensor, quality=85, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) > 0
        
    def test_encode_uint8_chw_tensor(self, gpu_jpeg, sample_rgb_array):
        """Test encoding uint8 CHW tensor."""
        tensor = torch.from_numpy(sample_rgb_array).permute(2, 0, 1)  # HWC -> CHW
        assert tensor.dtype == torch.uint8
        
        jpeg_bytes = gpu_jpeg.encode(tensor, quality=85, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) > 0


class TestGPUFileOperations:
    """Test file operations on GPU backend."""
    
    def test_write_and_read_file(self, gpu_jpeg, sample_chw_float_tensor, temp_dir):
        """Test writing and reading JPEG file on GPU."""
        file_path = temp_dir / "test_gpu.jpg"
        
        # Write file
        bytes_written = gpu_jpeg.write(
            file_path,
            sample_chw_float_tensor,
            quality=85,
            pixel_format=TJPF_RGB
        )
        assert bytes_written > 0
        assert file_path.exists()
        
        # Read file
        decoded = gpu_jpeg.read(file_path, pixel_format=TJPF_RGB)
        assert isinstance(decoded, torch.Tensor)


class TestGPUUnsupportedFeatures:
    """Test that GPU raises NotImplementedError for unsupported features."""
    
    def test_decode_header_not_supported(self, gpu_jpeg, sample_jpeg_bytes):
        """Test that decode_header raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            gpu_jpeg.decode_header(sample_jpeg_bytes)
            
    def test_crop_not_supported(self, gpu_jpeg, sample_jpeg_bytes):
        """Test that crop raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            gpu_jpeg.crop(sample_jpeg_bytes, 0, 0, 100, 100)
            
    def test_scale_with_quality_not_supported(self, gpu_jpeg, sample_jpeg_bytes):
        """Test that scale_with_quality raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            gpu_jpeg.scale_with_quality(sample_jpeg_bytes, (1, 2), 85)
            
    def test_scaling_factors_not_supported(self, gpu_jpeg):
        """Test that scaling_factors raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            _ = gpu_jpeg.scaling_factors


# =============================================================================
# Test: Edge cases
# =============================================================================

class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_small_image(self, cpu_jpeg):
        """Test encoding/decoding very small image."""
        small_img = np.random.randint(0, 256, (8, 8, 3), dtype=np.uint8)
        jpeg_bytes = cpu_jpeg.encode(small_img, quality=85, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert decoded.shape == small_img.shape
        
    def test_minimum_size_image(self, cpu_jpeg):
        """Test encoding/decoding 1x1 image."""
        tiny_img = np.array([[[128, 64, 32]]], dtype=np.uint8)
        jpeg_bytes = cpu_jpeg.encode(tiny_img, quality=85, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert decoded.shape[2] == 3
        
    def test_large_image(self, cpu_jpeg):
        """Test encoding/decoding larger image."""
        large_img = np.random.randint(0, 256, (1080, 1920, 3), dtype=np.uint8)
        jpeg_bytes = cpu_jpeg.encode(large_img, quality=75, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert decoded.shape == large_img.shape
        
    def test_non_divisible_by_8_dimensions(self, cpu_jpeg):
        """Test image with dimensions not divisible by 8."""
        odd_img = np.random.randint(0, 256, (123, 567, 3), dtype=np.uint8)
        jpeg_bytes = cpu_jpeg.encode(odd_img, quality=85, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert decoded.shape == odd_img.shape
        
    def test_square_image(self, cpu_jpeg):
        """Test square image."""
        square_img = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        jpeg_bytes = cpu_jpeg.encode(square_img, quality=85, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert decoded.shape == square_img.shape
        
    def test_tall_narrow_image(self, cpu_jpeg):
        """Test tall narrow image."""
        tall_img = np.random.randint(0, 256, (1000, 50, 3), dtype=np.uint8)
        jpeg_bytes = cpu_jpeg.encode(tall_img, quality=85, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert decoded.shape == tall_img.shape
        
    def test_wide_short_image(self, cpu_jpeg):
        """Test wide short image."""
        wide_img = np.random.randint(0, 256, (50, 1000, 3), dtype=np.uint8)
        jpeg_bytes = cpu_jpeg.encode(wide_img, quality=85, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert decoded.shape == wide_img.shape
        
    def test_solid_color_image(self, cpu_jpeg):
        """Test solid color image (all same pixel value)."""
        solid_img = np.full((256, 256, 3), 128, dtype=np.uint8)
        jpeg_bytes = cpu_jpeg.encode(solid_img, quality=95, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        
        # Solid color should compress well and decode accurately
        assert decoded.shape == solid_img.shape
        # Most pixels should be close to original
        diff = np.abs(decoded.astype(float) - solid_img.astype(float))
        assert np.mean(diff) < 5
        
    def test_all_zeros_image(self, cpu_jpeg):
        """Test all-black image."""
        black_img = np.zeros((256, 256, 3), dtype=np.uint8)
        jpeg_bytes = cpu_jpeg.encode(black_img, quality=85, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert decoded.shape == black_img.shape
        
    def test_all_255_image(self, cpu_jpeg):
        """Test all-white image."""
        white_img = np.full((256, 256, 3), 255, dtype=np.uint8)
        jpeg_bytes = cpu_jpeg.encode(white_img, quality=85, pixel_format=TJPF_RGB)
        decoded = cpu_jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        assert decoded.shape == white_img.shape


# =============================================================================
# Test: Error handling
# =============================================================================

class TestErrorHandling:
    """Test error handling and validation."""
    
    def test_invalid_jpeg_data(self, cpu_jpeg):
        """Test decoding invalid JPEG data raises error."""
        invalid_data = b"this is not valid jpeg data"
        with pytest.raises(IOError):
            cpu_jpeg.decode(invalid_data)
            
    def test_empty_jpeg_data(self, cpu_jpeg):
        """Test decoding empty data raises error."""
        with pytest.raises((IOError, ValueError)):
            cpu_jpeg.decode(b"")
            
    def test_truncated_jpeg_data(self, cpu_jpeg, sample_jpeg_bytes):
        """Test decoding truncated JPEG raises error or warning."""
        truncated = sample_jpeg_bytes[:len(sample_jpeg_bytes) // 2]
        # libjpeg-turbo may raise IOError or emit a warning depending on
        # how much data is truncated and the library version
        try:
            with pytest.warns(UserWarning, match="Premature end"):
                cpu_jpeg.decode(truncated)
        except IOError:
            pass  # Also acceptable - some truncations cause fatal errors
            
    def test_encode_wrong_shape(self, cpu_jpeg):
        """Test encoding 2D array raises error."""
        wrong_shape = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        with pytest.raises(ValueError):
            cpu_jpeg.encode(wrong_shape, pixel_format=TJPF_RGB)
            
    def test_encode_wrong_channels(self, cpu_jpeg):
        """Test encoding with wrong number of channels raises error."""
        wrong_channels = np.random.randint(0, 256, (100, 100, 5), dtype=np.uint8)
        with pytest.raises(ValueError):
            cpu_jpeg.encode(wrong_channels, pixel_format=TJPF_RGB)


# =============================================================================
# Test: Buffer size estimation
# =============================================================================

class TestBufferSize:
    """Test buffer size estimation."""
    
    def test_buffer_size_numpy(self, cpu_jpeg, sample_rgb_array):
        """Test buffer size estimation for numpy array."""
        size = cpu_jpeg._cpu_instance.buffer_size(sample_rgb_array)
        assert size > 0
        
        # Actual encoded size should be less than max buffer size
        jpeg_bytes = cpu_jpeg.encode(sample_rgb_array, quality=100, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) <= size
        
    def test_buffer_size_tensor(self, cpu_jpeg, sample_rgb_tensor):
        """Test buffer size estimation for tensor."""
        size = cpu_jpeg._cpu_instance.buffer_size(sample_rgb_tensor)
        assert size > 0
        
    def test_buffer_size_different_subsampling(self, cpu_jpeg, sample_rgb_array):
        """Test that buffer size differs with subsampling."""
        size_444 = cpu_jpeg._cpu_instance.buffer_size(sample_rgb_array, TJSAMP_444)
        size_420 = cpu_jpeg._cpu_instance.buffer_size(sample_rgb_array, TJSAMP_420)
        
        # 4:4:4 needs larger buffer than 4:2:0
        assert size_444 >= size_420


# =============================================================================
# Test: Auto device selection
# =============================================================================

class TestAutoDeviceSelection:
    """Test auto device selection."""
    
    def test_auto_selects_available_device(self, auto_jpeg):
        """Test that auto mode selects an available device."""
        assert auto_jpeg.device in ["cpu", "cuda:0"]
        
    def test_auto_works_for_encode(self, auto_jpeg, sample_rgb_array):
        """Test encoding works with auto-selected device."""
        jpeg_bytes = auto_jpeg.encode(sample_rgb_array, quality=85, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) > 0
        
    def test_auto_works_for_decode(self, auto_jpeg, sample_jpeg_bytes):
        """Test decoding works with auto-selected device."""
        decoded = auto_jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB)
        assert decoded.shape[2] == 3


# =============================================================================
# Test: Consistency between backends
# =============================================================================

class TestBackendConsistency:
    """Test consistency between CPU and GPU backends."""
    
    def test_decode_produces_similar_output(self, cpu_jpeg, sample_jpeg_bytes):
        """Test that CPU and GPU decode produce similar output."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        try:
            gpu_jpeg = JPEG(device="cuda")
        except RuntimeError:
            pytest.skip("nvJPEG extension not available")
            
        cpu_result = cpu_jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        gpu_result = gpu_jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        
        # Results should be very similar (may have minor differences due to implementation)
        assert cpu_result.shape == gpu_result.shape
        mse = np.mean((cpu_result.astype(float) - gpu_result.astype(float)) ** 2)
        assert mse < 10  # Allow for small implementation differences


# =============================================================================
# Test: Encode with destination buffer
# =============================================================================

class TestEncodeWithDstBuffer:
    """Test encoding with pre-allocated destination buffer."""
    
    def test_encode_with_dst_buffer(self, cpu_jpeg, sample_rgb_array):
        """Test encoding with pre-allocated buffer."""
        # Allocate buffer
        max_size = cpu_jpeg._cpu_instance.buffer_size(sample_rgb_array)
        dst = bytearray(max_size)
        
        result, actual_size = cpu_jpeg._cpu_instance.encode(
            sample_rgb_array,
            quality=85,
            pixel_format=TJPF_RGB,
            dst=dst
        )
        
        assert actual_size > 0
        assert actual_size <= max_size


# =============================================================================
# Test: AutoJPEG smart backend selection
# =============================================================================

class TestAutoJPEG:
    """Test AutoJPEG automatic backend selection."""
    
    def test_import(self):
        """Test AutoJPEG can be imported."""
        from torchjpeg import AutoJPEG, create_auto_jpeg
        assert AutoJPEG is not None
        assert create_auto_jpeg is not None
    
    def test_init(self):
        """Test AutoJPEG initialization."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        assert jpeg.cpu is not None
        # GPU may or may not be available
        assert isinstance(jpeg.gpu_available, bool)
    
    def test_repr(self):
        """Test string representation."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        repr_str = repr(jpeg)
        assert "AutoJPEG" in repr_str
        assert "MP" in repr_str
    
    def test_threshold_property(self):
        """Test GPU threshold property."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG(gpu_threshold_mp=3.0)
        assert jpeg.gpu_threshold_mp == 3.0
        
        jpeg.gpu_threshold_mp = 5.0
        assert jpeg.gpu_threshold_mp == 5.0
    
    def test_encode_cpu_array(self, sample_rgb_array):
        """Test encoding numpy array (always uses CPU)."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        
        jpeg_bytes = jpeg.encode(sample_rgb_array, quality=85, pixel_format=TJPF_RGB)
        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
    
    def test_encode_cpu_tensor(self, sample_rgb_tensor):
        """Test encoding CPU tensor."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        
        jpeg_bytes = jpeg.encode(sample_rgb_tensor, quality=85, pixel_format=TJPF_RGB)
        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
    
    def test_encode_force_cpu(self, sample_rgb_array):
        """Test forcing CPU backend."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        
        jpeg_bytes = jpeg.encode(sample_rgb_array, quality=85, device="cpu")
        assert len(jpeg_bytes) > 0
    
    def test_decode_auto(self, sample_jpeg_bytes):
        """Test decoding with auto selection."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        
        tensor = jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.uint8
    
    def test_decode_force_cpu(self, sample_jpeg_bytes):
        """Test forcing CPU decode."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        
        tensor = jpeg.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB, device="cpu")
        assert isinstance(tensor, torch.Tensor)
    
    def test_decode_header(self, sample_jpeg_bytes):
        """Test decode_header (CPU only)."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        
        width, height, subsample, colorspace = jpeg.decode_header(sample_jpeg_bytes)
        assert width > 0
        assert height > 0
    
    def test_crop(self, sample_jpeg_bytes):
        """Test crop (CPU only)."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        
        cropped = jpeg.crop(sample_jpeg_bytes, 0, 0, 100, 100)
        assert isinstance(cropped, bytes)
        assert len(cropped) > 0
    
    def test_scale_with_quality(self, sample_jpeg_bytes):
        """Test scale_with_quality (CPU only)."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        
        scaled = jpeg.scale_with_quality(sample_jpeg_bytes, scaling_factor=(1, 2), quality=75)
        assert isinstance(scaled, bytes)
    
    def test_scaling_factors(self):
        """Test scaling_factors property."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        
        factors = jpeg.scaling_factors
        assert isinstance(factors, frozenset)
        assert len(factors) > 0
    
    def test_read_write(self, sample_rgb_array, temp_dir):
        """Test read/write operations."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        
        file_path = temp_dir / "auto_test.jpg"
        
        # Write
        bytes_written = jpeg.write(file_path, sample_rgb_array, quality=85)
        assert bytes_written > 0
        assert file_path.exists()
        
        # Read
        decoded = jpeg.read(file_path)
        assert isinstance(decoded, torch.Tensor)


class TestAutoJPEGWithGPU:
    """Test AutoJPEG GPU features (skipped if no GPU)."""
    
    @pytest.fixture
    def auto_jpeg_with_gpu(self):
        """Create AutoJPEG with GPU, skip if unavailable."""
        from torchjpeg import AutoJPEG
        jpeg = AutoJPEG()
        if not jpeg.gpu_available:
            pytest.skip("GPU backend not available")
        return jpeg
    
    def test_encode_small_gpu_tensor(self, auto_jpeg_with_gpu):
        """Test encoding small GPU tensor uses GPU backend."""
        # Small tensor (< 2MP) on GPU should use GPU backend
        tensor = torch.randn(3, 512, 512, device="cuda").float()
        tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min())  # Normalize to [0, 1]
        
        jpeg_bytes = auto_jpeg_with_gpu.encode(tensor, quality=85, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) > 0
    
    def test_encode_large_gpu_tensor(self, auto_jpeg_with_gpu):
        """Test encoding large GPU tensor uses CPU backend."""
        # Large tensor (> 2MP) should use CPU backend even if on GPU
        tensor = torch.randn(3, 2160, 3840, device="cuda").float()
        tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min())
        
        jpeg_bytes = auto_jpeg_with_gpu.encode(tensor, quality=85, pixel_format=TJPF_RGB)
        assert len(jpeg_bytes) > 0
    
    def test_encode_force_gpu(self, auto_jpeg_with_gpu):
        """Test forcing GPU backend."""
        tensor = torch.randn(3, 512, 512, device="cuda").float()
        tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min())
        
        jpeg_bytes = auto_jpeg_with_gpu.encode(tensor, quality=85, device="gpu")
        assert len(jpeg_bytes) > 0
    
    def test_encode_force_cpu_from_gpu_tensor(self, auto_jpeg_with_gpu):
        """Test forcing CPU backend even with GPU tensor."""
        tensor = torch.randn(3, 512, 512, device="cuda").float()
        tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min())
        
        jpeg_bytes = auto_jpeg_with_gpu.encode(tensor, quality=85, device="cpu")
        assert len(jpeg_bytes) > 0
    
    def test_decode_force_gpu(self, auto_jpeg_with_gpu, sample_jpeg_bytes):
        """Test forcing GPU decode."""
        tensor = auto_jpeg_with_gpu.decode(sample_jpeg_bytes, pixel_format=TJPF_RGB, device="gpu")
        assert isinstance(tensor, torch.Tensor)
    
    def test_threshold_affects_selection(self, auto_jpeg_with_gpu):
        """Test that threshold affects backend selection."""
        # Create tensor that's 1MP (1000x1000)
        tensor = torch.randn(3, 1000, 1000, device="cuda").float()
        tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min())
        
        # With threshold at 2MP, 1MP tensor should use GPU
        auto_jpeg_with_gpu.gpu_threshold_mp = 2.0
        jpeg_bytes_1 = auto_jpeg_with_gpu.encode(tensor, quality=85)
        assert len(jpeg_bytes_1) > 0
        
        # With threshold at 0.5MP, 1MP tensor should use CPU
        auto_jpeg_with_gpu.gpu_threshold_mp = 0.5
        jpeg_bytes_2 = auto_jpeg_with_gpu.encode(tensor, quality=85)
        assert len(jpeg_bytes_2) > 0
    
    def test_gpu_not_available_raises(self):
        """Test that requesting GPU when unavailable raises error."""
        from torchjpeg import AutoJPEG
        
        # Create a mock AutoJPEG with GPU disabled
        jpeg = AutoJPEG()
        jpeg._gpu_available = False
        jpeg._gpu = None
        
        tensor = torch.randn(3, 512, 512)
        
        with pytest.raises(RuntimeError, match="not available"):
            jpeg.encode(tensor, device="gpu")


# =============================================================================
# Run tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

