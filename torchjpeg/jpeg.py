"""
Unified JPEG encoder/decoder for PyTorch.

Provides a consistent interface for both CPU (libjpeg-turbo) and GPU (nvJPEG) backends.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional, Tuple, Union

import numpy as np
import torch

from torchjpeg.constants import (
    PIXEL_SIZE,
    TJPF_BGR,
    TJPF_RGB,
    TJSAMP_420,
    TJSAMP_422,
)

DeviceType = Literal["cpu", "cuda", "auto"]


class JPEG:
    """
    Unified JPEG encoder/decoder with CPU and GPU support.
    
    This class provides a consistent interface for JPEG encoding and decoding
    operations using either CPU (libjpeg-turbo) or GPU (nvJPEG) backends.
    
    Parameters
    ----------
    device : str, optional
        Device to use for encoding/decoding. Options:
        - "cpu": Use libjpeg-turbo (TurboJPEG)
        - "cuda" or "cuda:N": Use nvJPEG on specified GPU
        - "auto": Automatically select GPU if available, else CPU
        Default: "auto"
    lib_path : str, optional
        Path to libjpeg-turbo library (CPU mode only). Default: None (auto-detect)
    
    Examples
    --------
    >>> from torchjpeg import JPEG, TJPF_RGB
    >>> 
    >>> # Auto-select best available backend
    >>> jpeg = JPEG()
    >>> 
    >>> # Force CPU
    >>> jpeg_cpu = JPEG(device="cpu")
    >>> 
    >>> # Force GPU
    >>> jpeg_gpu = JPEG(device="cuda")
    >>> 
    >>> # Decode JPEG to tensor
    >>> with open("image.jpg", "rb") as f:
    ...     data = f.read()
    >>> tensor = jpeg.decode(data, pixel_format=TJPF_RGB)
    >>> 
    >>> # Encode tensor to JPEG
    >>> jpeg_bytes = jpeg.encode(tensor, quality=95, pixel_format=TJPF_RGB)
    """
    
    _cpu_backend = None
    _gpu_backend = None
    _gpu_available = None
    
    def __init__(
        self,
        device: DeviceType = "auto",
        lib_path: Optional[str] = None,
    ):
        self._device = self._resolve_device(device)
        self._lib_path = lib_path
        self._cpu_instance = None
        self._gpu_instance = None
        
        # Initialize appropriate backend
        if self._device.startswith("cuda"):
            self._init_gpu()
        else:
            self._init_cpu()
    
    @classmethod
    def _check_gpu_available(cls) -> bool:
        """Check if GPU backend is available."""
        if cls._gpu_available is None:
            if not torch.cuda.is_available():
                cls._gpu_available = False
            else:
                try:
                    from _torchjpeg_cuda import NvJPEG
                    cls._gpu_backend = NvJPEG
                    cls._gpu_available = True
                except ImportError:
                    cls._gpu_available = False
        return cls._gpu_available
    
    @classmethod
    def _get_cpu_backend(cls):
        """Get CPU backend class."""
        if cls._cpu_backend is None:
            from torchjpeg.turbojpeg import TurboJPEG
            cls._cpu_backend = TurboJPEG
        return cls._cpu_backend
    
    def _resolve_device(self, device: DeviceType) -> str:
        """Resolve device string to actual device."""
        if device == "auto":
            if self._check_gpu_available():
                return "cuda:0"
            return "cpu"
        elif device == "cuda":
            return "cuda:0"
        elif device.startswith("cuda:"):
            return device
        elif device == "cpu":
            return "cpu"
        else:
            raise ValueError(f"Invalid device: {device}. Expected 'cpu', 'cuda', 'cuda:N', or 'auto'")
    
    def _init_cpu(self):
        """Initialize CPU backend."""
        TurboJPEG = self._get_cpu_backend()
        self._cpu_instance = TurboJPEG(lib_path=self._lib_path)
    
    def _init_gpu(self):
        """Initialize GPU backend."""
        if not self._check_gpu_available():
            raise RuntimeError(
                "GPU backend (nvJPEG) is not available. "
                "Make sure CUDA is available and the nvJPEG extension is installed."
            )
        # Parse device index
        if ":" in self._device:
            device_idx = int(self._device.split(":")[1])
        else:
            device_idx = 0
        
        # Set CUDA device
        with torch.cuda.device(device_idx):
            self._gpu_instance = self._gpu_backend()
        self._device_idx = device_idx
    
    @property
    def device(self) -> str:
        """Get the current device."""
        return self._device
    
    @property
    def is_gpu(self) -> bool:
        """Check if using GPU backend."""
        return self._device.startswith("cuda")
    
    def decode(
        self,
        jpeg_buf: bytes,
        pixel_format: int = TJPF_RGB,
        scaling_factor: Optional[Tuple[int, int]] = None,
        flags: int = 0,
        dst: Optional[torch.Tensor] = None,
        as_tensor: bool = True,
    ) -> Union[torch.Tensor, np.ndarray]:
        """
        Decode JPEG data to image tensor or array.
        
        Parameters
        ----------
        jpeg_buf : bytes
            JPEG image data as bytes.
        pixel_format : int, optional
            Output pixel format. Default: TJPF_RGB (RGB format).
            Common options: TJPF_RGB, TJPF_BGR
        scaling_factor : tuple, optional
            Scaling factor as (numerator, denominator) for CPU backend.
            GPU backend ignores this parameter.
        flags : int, optional
            Decoding flags for CPU backend. Default: 0.
        dst : torch.Tensor, optional
            Pre-allocated destination tensor. Default: None (allocate new).
        as_tensor : bool, optional
            If True, return PyTorch tensor. If False, return numpy array.
            Default: True.
        
        Returns
        -------
        torch.Tensor or numpy.ndarray
            Decoded image as HWC tensor/array with dtype uint8.
            Shape: (height, width, channels)
        
        Notes
        -----
        - GPU backend always decodes to BGR format internally, then converts
          to requested pixel format.
        - For best GPU performance, use TJPF_BGR as pixel_format.
        """
        if self.is_gpu:
            return self._decode_gpu(jpeg_buf, pixel_format, as_tensor)
        else:
            return self._decode_cpu(jpeg_buf, pixel_format, scaling_factor, flags, dst, as_tensor)
    
    def _decode_cpu(
        self,
        jpeg_buf: bytes,
        pixel_format: int,
        scaling_factor: Optional[Tuple[int, int]],
        flags: int,
        dst: Optional[torch.Tensor],
        as_tensor: bool,
    ) -> Union[torch.Tensor, np.ndarray]:
        """Decode using CPU backend."""
        return self._cpu_instance.decode(
            jpeg_buf,
            pixel_format=pixel_format,
            scaling_factor=scaling_factor,
            flags=flags,
            dst=dst,
            as_tensor=as_tensor,
        )
    
    def _decode_gpu(
        self,
        jpeg_buf: bytes,
        pixel_format: int,
        as_tensor: bool,
    ) -> Union[torch.Tensor, np.ndarray]:
        """Decode using GPU backend."""
        # nvJPEG decodes to HWC BGR numpy array
        result = self._gpu_instance.decode(jpeg_buf)
        
        # Convert BGR to requested pixel format if needed
        if pixel_format == TJPF_RGB:
            result = result[:, :, ::-1].copy()
        elif pixel_format != TJPF_BGR:
            # For other formats, we need more complex conversion
            # Currently only RGB and BGR are well-supported on GPU
            pass
        
        if as_tensor:
            return torch.from_numpy(result)
        return result
    
    def encode(
        self,
        image: Union[torch.Tensor, np.ndarray],
        quality: int = 85,
        pixel_format: int = TJPF_RGB,
        jpeg_subsample: int = TJSAMP_422,
        flags: int = 0,
    ) -> bytes:
        """
        Encode image tensor or array to JPEG data.
        
        Parameters
        ----------
        image : torch.Tensor or numpy.ndarray
            Input image. Supported formats:
            - HWC uint8 array/tensor (height, width, channels)
            - CHW float tensor in [0, 1] or [-1, 1] range (GPU backend auto-converts)
            - NCHW tensor with N=1 (GPU backend only)
        quality : int, optional
            JPEG quality (1-100). Default: 85.
        pixel_format : int, optional
            Input pixel format. Default: TJPF_RGB.
            Use TJPF_BGR if your image is in BGR format.
        jpeg_subsample : int, optional
            Chrominance subsampling. Default: TJSAMP_422.
            Options: TJSAMP_444, TJSAMP_422, TJSAMP_420
        flags : int, optional
            Encoding flags for CPU backend. Default: 0.
        
        Returns
        -------
        bytes
            JPEG encoded image data.
        
        Notes
        -----
        - GPU backend accepts CHW float tensors directly and handles conversion.
        - For best performance, match pixel_format to your image's actual format.
        """
        if self.is_gpu:
            return self._encode_gpu(image, quality, pixel_format)
        else:
            return self._encode_cpu(image, quality, pixel_format, jpeg_subsample, flags)
    
    def _encode_cpu(
        self,
        image: Union[torch.Tensor, np.ndarray],
        quality: int,
        pixel_format: int,
        jpeg_subsample: int,
        flags: int,
    ) -> bytes:
        """Encode using CPU backend."""
        return self._cpu_instance.encode(
            image,
            quality=quality,
            pixel_format=pixel_format,
            jpeg_subsample=jpeg_subsample,
            flags=flags,
        )
    
    def _encode_gpu(
        self,
        image: Union[torch.Tensor, np.ndarray],
        quality: int,
        pixel_format: int,
    ) -> bytes:
        """Encode using GPU backend.
        
        For GPU tensors, the C++ code now handles all preprocessing on GPU
        and passes directly to nvJPEG, avoiding CPU round-trips.
        """
        # Handle numpy array
        if isinstance(image, np.ndarray):
            # Assume HWC format, convert to tensor
            image = torch.from_numpy(image)
        
        # Handle HWC uint8 tensor (convert to CHW for nvJPEG)
        if image.dim() == 3 and image.shape[2] in [1, 3, 4]:
            # HWC format - convert to CHW
            image = image.permute(2, 0, 1)
        
        # Handle pixel format - nvJPEG expects BGR in CHW format
        # Our C++ code handles CHW RGB input by converting internally
        if pixel_format == TJPF_BGR:
            # Already in expected format for internal conversion
            pass
        elif pixel_format == TJPF_RGB:
            # The C++ code expects RGB input in CHW and converts to BGR
            pass
        
        return self._gpu_instance.encode(image, quality)
    
    def prepare_for_cpu_encode(
        self,
        image: torch.Tensor,
    ) -> np.ndarray:
        """Convert GPU tensor to CPU numpy array using optimized pinned memory path.
        
        This method is useful when you have a GPU tensor but want to use the CPU
        (TurboJPEG) backend for encoding. It uses pinned memory for fast GPU->CPU
        transfer and performs all dtype conversion on the GPU.
        
        Parameters
        ----------
        image : torch.Tensor
            CHW float tensor on GPU in [0, 1] or [-1, 1] range, or uint8 tensor.
        
        Returns
        -------
        numpy.ndarray
            HWC uint8 array ready for TurboJPEG encoding.
        
        Notes
        -----
        This method requires the GPU backend to be available.
        """
        if not self._check_gpu_available():
            raise RuntimeError("GPU backend required for prepare_for_cpu_encode")
        
        if self._gpu_instance is None:
            # Initialize GPU backend if not already done
            self._init_gpu()
        
        return self._gpu_instance.prepare_for_cpu_encode(image)
    
    def read(self, path: Union[str, Path], pixel_format: int = TJPF_RGB, **kwargs) -> torch.Tensor:
        """
        Read and decode a JPEG file.
        
        Parameters
        ----------
        path : str or Path
            Path to JPEG file.
        pixel_format : int, optional
            Output pixel format. Default: TJPF_RGB.
        **kwargs
            Additional arguments passed to decode().
        
        Returns
        -------
        torch.Tensor
            Decoded image as HWC tensor with dtype uint8.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        if self.is_gpu:
            # GPU backend has native file reading
            result = self._gpu_instance.read(str(path))
            if pixel_format == TJPF_RGB:
                result = result[:, :, ::-1].copy()
            return torch.from_numpy(result)
        else:
            with open(path, "rb") as f:
                jpeg_buf = f.read()
            return self.decode(jpeg_buf, pixel_format=pixel_format, **kwargs)
    
    def write(
        self,
        path: Union[str, Path],
        image: Union[torch.Tensor, np.ndarray],
        quality: int = 85,
        pixel_format: int = TJPF_RGB,
        **kwargs,
    ) -> int:
        """
        Encode and write image to a JPEG file.
        
        Parameters
        ----------
        path : str or Path
            Output file path.
        image : torch.Tensor or numpy.ndarray
            Image to encode.
        quality : int, optional
            JPEG quality (1-100). Default: 85.
        pixel_format : int, optional
            Input pixel format. Default: TJPF_RGB.
        **kwargs
            Additional arguments passed to encode().
        
        Returns
        -------
        int
            Number of bytes written.
        """
        path = Path(path)
        
        if self.is_gpu and isinstance(image, torch.Tensor):
            # GPU backend has native file writing
            return self._gpu_instance.write(str(path), image, quality)
        else:
            jpeg_buf = self.encode(image, quality=quality, pixel_format=pixel_format, **kwargs)
            with open(path, "wb") as f:
                return f.write(jpeg_buf)
    
    def decode_header(self, jpeg_buf: bytes) -> Tuple[int, int, int, int]:
        """
        Decode JPEG header to get image properties.
        
        Parameters
        ----------
        jpeg_buf : bytes
            JPEG image data.
        
        Returns
        -------
        tuple
            (width, height, subsample, colorspace)
        
        Notes
        -----
        This method is only available on the CPU backend.
        """
        if self.is_gpu:
            raise NotImplementedError("decode_header is not supported on GPU backend")
        return self._cpu_instance.decode_header(jpeg_buf)
    
    def crop(
        self,
        jpeg_buf: bytes,
        x: int,
        y: int,
        w: int,
        h: int,
        preserve: bool = False,
        gray: bool = False,
        copynone: bool = False,
    ) -> bytes:
        """
        Losslessly crop a JPEG image.
        
        Parameters
        ----------
        jpeg_buf : bytes
            JPEG image data.
        x, y : int
            Top-left corner of crop region.
        w, h : int
            Width and height of crop region.
        preserve : bool, optional
            Preserve exact crop region. Default: False.
        gray : bool, optional
            Convert to grayscale. Default: False.
        copynone : bool, optional
            Do not copy EXIF data. Default: False.
        
        Returns
        -------
        bytes
            Cropped JPEG data.
        
        Notes
        -----
        This method is only available on the CPU backend.
        """
        if self.is_gpu:
            raise NotImplementedError("Lossless crop is not supported on GPU backend")
        return self._cpu_instance.crop(jpeg_buf, x, y, w, h, preserve, gray, copynone)
    
    def scale_with_quality(
        self,
        jpeg_buf: bytes,
        scaling_factor: Optional[Tuple[int, int]] = None,
        quality: int = 85,
        flags: int = 0,
    ) -> bytes:
        """
        Scale and re-encode a JPEG image with specified quality.
        
        Parameters
        ----------
        jpeg_buf : bytes
            JPEG image data.
        scaling_factor : tuple, optional
            Scaling factor as (numerator, denominator).
        quality : int, optional
            Output JPEG quality. Default: 85.
        flags : int, optional
            Processing flags. Default: 0.
        
        Returns
        -------
        bytes
            Re-encoded JPEG data.
        
        Notes
        -----
        This method is only available on the CPU backend.
        """
        if self.is_gpu:
            raise NotImplementedError("scale_with_quality is not supported on GPU backend")
        return self._cpu_instance.scale_with_quality(jpeg_buf, scaling_factor, quality, flags)
    
    @property
    def scaling_factors(self) -> frozenset:
        """
        Get available scaling factors for CPU backend.
        
        Returns
        -------
        frozenset
            Set of (numerator, denominator) tuples.
        
        Notes
        -----
        This property is only available on the CPU backend.
        """
        if self.is_gpu:
            raise NotImplementedError("scaling_factors is not available on GPU backend")
        return self._cpu_instance.scaling_factors
    
    def __repr__(self) -> str:
        backend = "nvJPEG (GPU)" if self.is_gpu else "TurboJPEG (CPU)"
        return f"JPEG(device='{self._device}', backend={backend})"

