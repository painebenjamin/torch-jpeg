"""
TorchJPEG: Smart JPEG codec that automatically selects the optimal backend.

Automatically chooses between CPU (TurboJPEG) and GPU (nvJPEG) based on:
- Input tensor location (GPU vs CPU)
- Image size (≤2MP uses GPU, >2MP uses CPU for encoding)
- Availability of backends

Provides the same interface as JPEG with an optional `device` override parameter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Tuple, Union

import numpy as np
import torch

from torchjpeg.jpeg import JPEG
from torchjpeg.constants import (
    TJPF_RGB,
    TJSAMP_422,
)


# Threshold in megapixels - GPU is faster below this for encoding from GPU tensors
GPU_MEGAPIXEL_THRESHOLD = 2.0

DeviceOverride = Literal["cpu", "gpu", "auto"]


class TorchJPEG:
    """
    Smart JPEG encoder/decoder that automatically selects the optimal backend.
    
    Initializes both CPU and GPU backends (if available) and automatically
    routes operations to the fastest backend based on:
    
    - **Input location**: GPU tensors use GPU backend when beneficial
    - **Image size**: Images ≤2MP use GPU, >2MP use CPU (for encoding)
    - **Operation type**: Some operations are CPU-only (crop, scale_with_quality)
    
    Parameters
    ----------
    gpu_threshold_mp : float, optional
        Megapixel threshold for GPU vs CPU selection. Default: 2.0 MP.
        Images at or below this size use GPU (if input is on GPU).
        Images above this size use CPU.
    
    Examples
    --------
    >>> from torchjpeg import TorchJPEG, TJPF_RGB
    >>> import torch
    >>> 
    >>> # Create smart codec
    >>> jpeg = TorchJPEG()
    >>> 
    >>> # Torchmatic backend selection
    >>> gpu_tensor = torch.randn(3, 512, 512, device="cuda")
    >>> jpeg_bytes = jpeg.encode(gpu_tensor)  # Uses GPU (small image on GPU)
    >>> 
    >>> large_gpu_tensor = torch.randn(3, 2160, 3840, device="cuda")
    >>> jpeg_bytes = jpeg.encode(large_gpu_tensor)  # Uses CPU (large image)
    >>> 
    >>> # Force specific backend
    >>> jpeg_bytes = jpeg.encode(gpu_tensor, device="cpu")  # Force CPU
    >>> jpeg_bytes = jpeg.encode(gpu_tensor, device="gpu")  # Force GPU
    """
    
    def __init__(self, gpu_threshold_mp: float = GPU_MEGAPIXEL_THRESHOLD):
        self._gpu_threshold_mp = gpu_threshold_mp
        self._cpu: Optional[JPEG] = None
        self._gpu: Optional[JPEG] = None
        self._gpu_available = False
        
        # Always initialize CPU backend
        self._cpu = JPEG(device="cpu")
        
        # Try to initialize GPU backend
        if torch.cuda.is_available():
            try:
                self._gpu = JPEG(device="cuda")
                self._gpu_available = True
            except RuntimeError:
                # nvJPEG extension not available
                pass
    
    @property
    def gpu_available(self) -> bool:
        """Check if GPU backend is available."""
        return self._gpu_available
    
    @property
    def gpu_threshold_mp(self) -> float:
        """Get the megapixel threshold for GPU selection."""
        return self._gpu_threshold_mp
    
    @gpu_threshold_mp.setter
    def gpu_threshold_mp(self, value: float):
        """Set the megapixel threshold for GPU selection."""
        self._gpu_threshold_mp = value
    
    @property
    def cpu(self) -> JPEG:
        """Get the CPU backend directly."""
        return self._cpu
    
    @property
    def gpu(self) -> Optional[JPEG]:
        """Get the GPU backend directly (None if not available)."""
        return self._gpu
    
    def _get_image_megapixels(self, image: Union[torch.Tensor, np.ndarray]) -> float:
        """Calculate image size in megapixels."""
        if isinstance(image, torch.Tensor):
            if image.dim() == 4:  # NCHW
                _, _, h, w = image.shape
            elif image.dim() == 3:
                if image.shape[0] in [1, 3, 4]:  # CHW
                    _, h, w = image.shape
                else:  # HWC
                    h, w, _ = image.shape
            else:
                raise ValueError(f"Unsupported tensor dimensions: {image.dim()}")
        else:  # numpy array - assume HWC
            h, w = image.shape[:2]
        
        return (h * w) / 1_000_000
    
    def _is_gpu_tensor(self, image: Union[torch.Tensor, np.ndarray]) -> bool:
        """Check if image is a GPU tensor."""
        return isinstance(image, torch.Tensor) and image.is_cuda
    
    def _select_backend_for_encode(
        self,
        image: Union[torch.Tensor, np.ndarray],
        device: DeviceOverride = "auto",
    ) -> JPEG:
        """Select the best backend for encoding."""
        # Handle explicit override
        if device == "cpu":
            return self._cpu
        elif device == "gpu":
            if not self._gpu_available:
                raise RuntimeError("GPU backend requested but not available")
            return self._gpu
        
        # Torch selection
        if not self._gpu_available:
            return self._cpu
        
        # Check if input is on GPU and small enough
        if self._is_gpu_tensor(image):
            mp = self._get_image_megapixels(image)
            if mp <= self._gpu_threshold_mp:
                return self._gpu
        
        return self._cpu
    
    def _select_backend_for_decode(
        self,
        device: DeviceOverride = "auto",
    ) -> JPEG:
        """Select the best backend for decoding."""
        # Handle explicit override
        if device == "cpu":
            return self._cpu
        elif device == "gpu":
            if not self._gpu_available:
                raise RuntimeError("GPU backend requested but not available")
            return self._gpu
        
        # For decoding, CPU is generally faster for single images
        # GPU decode is mainly useful when you need the result on GPU anyway
        return self._cpu
    
    def _prepare_image_for_cpu(self, image: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        """Prepare image for CPU backend - move to CPU and convert format if needed."""
        if isinstance(image, torch.Tensor) and image.is_cuda:
            # GPU tensor going to CPU backend needs conversion
            # Handle CHW float -> HWC uint8 conversion
            if image.dim() == 4:  # NCHW
                image = image.squeeze(0)
            
            if image.dim() == 3 and image.shape[0] in [1, 3, 4]:  # CHW format
                # Convert to float32, scale, and move to CPU
                img = image.float()
                
                # Detect range
                min_val = img.min().item()
                if min_val < 0:
                    # [-1, 1] -> [0, 1]
                    img = (img + 1.0) / 2.0
                
                # Scale to [0, 255] and convert to uint8 HWC
                img = img.mul(255).clamp(0, 255).byte()
                img = img.permute(1, 2, 0).cpu().numpy()
                return img
            else:
                # Already HWC, just move to CPU
                return image.cpu()
        return image
    
    def _prepare_image_for_cpu_fast(self, image: torch.Tensor) -> np.ndarray:
        """Prepare GPU tensor for CPU backend using optimized pinned memory path.
        
        This method performs all dtype/format conversion on GPU and uses pinned
        memory for fast transfer. Requires GPU backend to be available.
        """
        if not self._gpu_available:
            # Fall back to regular path
            return self._prepare_image_for_cpu(image)
        
        # Use the GPU backend's optimized preparation method
        return self._gpu.prepare_for_cpu_encode(image)
    
    def encode(
        self,
        image: Union[torch.Tensor, np.ndarray],
        quality: int = 85,
        pixel_format: int = TJPF_RGB,
        jpeg_subsample: int = TJSAMP_422,
        flags: int = 0,
        device: DeviceOverride = "auto",
        use_fast_path: bool = True,
    ) -> bytes:
        """
        Encode image to JPEG bytes with automatic backend selection.
        
        Parameters
        ----------
        image : torch.Tensor or numpy.ndarray
            Input image. Supported formats:
            - HWC uint8 array/tensor
            - CHW float tensor in [0, 1] or [-1, 1] range
            - NCHW tensor with N=1
        quality : int, optional
            JPEG quality (1-100). Default: 85.
        pixel_format : int, optional
            Input pixel format. Default: TJPF_RGB.
        jpeg_subsample : int, optional
            Chrominance subsampling. Default: TJSAMP_422.
        flags : int, optional
            Encoding flags (CPU only). Default: 0.
        device : str, optional
            Backend override: "auto", "cpu", or "gpu". Default: "auto".
        use_fast_path : bool, optional
            Use optimized fast path for GPU tensors. Default: True.
            When True and using CPU backend with GPU tensor input,
            uses pinned memory and GPU-side preprocessing for faster transfer.
        
        Returns
        -------
        bytes
            JPEG encoded image data.
        """
        backend = self._select_backend_for_encode(image, device)
        
        # If using CPU backend with GPU tensor, need to prepare the image
        if backend is self._cpu and isinstance(image, torch.Tensor) and image.is_cuda:
            if use_fast_path and self._gpu_available:
                image = self._prepare_image_for_cpu_fast(image)
            else:
                image = self._prepare_image_for_cpu(image)
        
        return backend.encode(
            image,
            quality=quality,
            pixel_format=pixel_format,
            jpeg_subsample=jpeg_subsample,
            flags=flags,
        )
    
    def encode_fast(
        self,
        image: torch.Tensor,
        quality: int = 85,
        jpeg_subsample: int = TJSAMP_422,
    ) -> bytes:
        """
        Fast JPEG encoding optimized for GPU tensors (CHW bfloat16/float/uint8).
        
        This method is specifically optimized for the common ML inference case:
        - CHW float/bfloat16 tensor on GPU in [0, 1] or [-1, 1] range
        - Uses GPU-side preprocessing (dtype conversion, permutation, format conversion)
        - Uses nvJPEG for GPU encoding OR pinned memory for fast CPU encoding
        
        When GPU is busy (e.g., during model inference), this may route to CPU
        (TurboJPEG) backend with optimized pinned memory transfer.
        
        Parameters
        ----------
        image : torch.Tensor
            CHW tensor on GPU. Supports:
            - float32, float16, bfloat16 in [0, 1] or [-1, 1] range
            - uint8 in [0, 255] range
        quality : int, optional
            JPEG quality (1-100). Default: 85.
        jpeg_subsample : int, optional
            Chrominance subsampling. Default: TJSAMP_422.
        
        Returns
        -------
        bytes
            JPEG encoded image data.
        
        Notes
        -----
        This method assumes RGB pixel format for input.
        For maximum speed with GPU tensors, all preprocessing is done on GPU:
        - bfloat16/float16/float32 -> uint8 conversion on GPU
        - CHW -> HWC permutation on GPU
        - RGB -> BGR conversion on GPU
        - For nvJPEG: direct GPU buffer pass (no CPU round-trip)
        - For TurboJPEG: pinned memory async transfer
        """
        if not isinstance(image, torch.Tensor):
            raise TypeError("encode_fast requires a torch.Tensor input")
        
        if not image.is_cuda:
            # CPU tensor - use regular encode path
            return self.encode(image, quality=quality, jpeg_subsample=jpeg_subsample)
        
        # For GPU tensors, use GPU backend if available
        # The C++ code handles all preprocessing on GPU
        if self._gpu_available:
            return self._gpu.encode(image, quality=quality, pixel_format=TJPF_RGB)
        else:
            # Fall back to CPU with fast pinned memory path
            # This still does GPU-side preprocessing if GPU backend init is available
            prepared = self._prepare_image_for_cpu(image)
            return self._cpu.encode(
                prepared,
                quality=quality,
                pixel_format=TJPF_RGB,
                jpeg_subsample=jpeg_subsample,
            )
    
    def decode(
        self,
        jpeg_buf: bytes,
        pixel_format: int = TJPF_RGB,
        scaling_factor: Optional[Tuple[int, int]] = None,
        flags: int = 0,
        dst: Optional[torch.Tensor] = None,
        as_tensor: bool = True,
        device: DeviceOverride = "auto",
    ) -> Union[torch.Tensor, np.ndarray]:
        """
        Decode JPEG bytes to image with automatic backend selection.
        
        Parameters
        ----------
        jpeg_buf : bytes
            JPEG image data.
        pixel_format : int, optional
            Output pixel format. Default: TJPF_RGB.
        scaling_factor : tuple, optional
            Scaling factor as (num, denom) for CPU backend.
        flags : int, optional
            Decoding flags (CPU only). Default: 0.
        dst : torch.Tensor, optional
            Pre-allocated destination tensor.
        as_tensor : bool, optional
            Return PyTorch tensor if True. Default: True.
        device : str, optional
            Backend override: "auto", "cpu", or "gpu". Default: "auto".
        
        Returns
        -------
        torch.Tensor or numpy.ndarray
            Decoded image as HWC tensor/array with dtype uint8.
        """
        backend = self._select_backend_for_decode(device)
        return backend.decode(
            jpeg_buf,
            pixel_format=pixel_format,
            scaling_factor=scaling_factor,
            flags=flags,
            dst=dst,
            as_tensor=as_tensor,
        )
    
    def read(
        self,
        path: Union[str, Path],
        pixel_format: int = TJPF_RGB,
        device: DeviceOverride = "auto",
        **kwargs,
    ) -> torch.Tensor:
        """
        Read and decode a JPEG file.
        
        Parameters
        ----------
        path : str or Path
            Path to JPEG file.
        pixel_format : int, optional
            Output pixel format. Default: TJPF_RGB.
        device : str, optional
            Backend override: "auto", "cpu", or "gpu". Default: "auto".
        **kwargs
            Additional arguments passed to decode().
        
        Returns
        -------
        torch.Tensor
            Decoded image as HWC tensor with dtype uint8.
        """
        backend = self._select_backend_for_decode(device)
        return backend.read(path, pixel_format=pixel_format, **kwargs)
    
    def write(
        self,
        path: Union[str, Path],
        image: Union[torch.Tensor, np.ndarray],
        quality: int = 85,
        pixel_format: int = TJPF_RGB,
        device: DeviceOverride = "auto",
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
        device : str, optional
            Backend override: "auto", "cpu", or "gpu". Default: "auto".
        **kwargs
            Additional arguments passed to encode().
        
        Returns
        -------
        int
            Number of bytes written.
        """
        backend = self._select_backend_for_encode(image, device)
        
        # If using CPU backend with GPU tensor, need to prepare the image
        if backend is self._cpu and isinstance(image, torch.Tensor) and image.is_cuda:
            image = self._prepare_image_for_cpu(image)
        
        return backend.write(path, image, quality=quality, pixel_format=pixel_format, **kwargs)
    
    def decode_header(self, jpeg_buf: bytes) -> Tuple[int, int, int, int]:
        """
        Decode JPEG header to get image properties (CPU only).
        
        Parameters
        ----------
        jpeg_buf : bytes
            JPEG image data.
        
        Returns
        -------
        tuple
            (width, height, subsample, colorspace)
        """
        return self._cpu.decode_header(jpeg_buf)
    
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
        Losslessly crop a JPEG image (CPU only).
        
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
        """
        return self._cpu.crop(jpeg_buf, x, y, w, h, preserve, gray, copynone)
    
    def scale_with_quality(
        self,
        jpeg_buf: bytes,
        scaling_factor: Optional[Tuple[int, int]] = None,
        quality: int = 85,
        flags: int = 0,
    ) -> bytes:
        """
        Scale and re-encode a JPEG image (CPU only).
        
        Parameters
        ----------
        jpeg_buf : bytes
            JPEG image data.
        scaling_factor : tuple, optional
            Scaling factor as (num, denom).
        quality : int, optional
            Output JPEG quality. Default: 85.
        flags : int, optional
            Processing flags. Default: 0.
        
        Returns
        -------
        bytes
            Re-encoded JPEG data.
        """
        return self._cpu.scale_with_quality(jpeg_buf, scaling_factor, quality, flags)
    
    @property
    def scaling_factors(self) -> frozenset:
        """
        Get available scaling factors (CPU only).
        
        Returns
        -------
        frozenset
            Set of (numerator, denominator) tuples.
        """
        return self._cpu.scaling_factors
    
    def __repr__(self) -> str:
        gpu_status = "available" if self._gpu_available else "not available"
        return f"TorchJPEG(gpu={gpu_status}, threshold={self._gpu_threshold_mp}MP)"


# Convenience function
def create_torch_jpeg(gpu_threshold_mp: float = GPU_MEGAPIXEL_THRESHOLD) -> TorchJPEG:
    """
    Create an TorchJPEG instance with automatic backend selection.
    
    Parameters
    ----------
    gpu_threshold_mp : float, optional
        Megapixel threshold for GPU vs CPU selection. Default: 2.0 MP.
    
    Returns
    -------
    TorchJPEG
        Smart JPEG codec instance.
    """
    return TorchJPEG(gpu_threshold_mp=gpu_threshold_mp)

