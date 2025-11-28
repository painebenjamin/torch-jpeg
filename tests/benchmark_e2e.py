#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
TorchJPEG End-to-End Benchmark

Realistic benchmark starting from CHW bfloat16 CUDA tensors.
This measures the FULL pipeline including:
- Type conversion (bfloat16 -> float32 -> uint8)
- Memory transfer (GPU -> CPU)
- Format conversion (CHW -> HWC)
- JPEG encoding

This is the realistic use case for ML inference pipelines.
"""

import base64
import gc
import io
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import torchjpeg
from torchjpeg import JPEG, TorchJPEG, TJPF_RGB, TJPF_BGR


# =============================================================================
# Configuration
# =============================================================================

WARMUP_ITERATIONS = 10
BENCHMARK_ITERATIONS = 100
JPEG_QUALITY = 85

OUTPUT_DIR = Path(__file__).parent / "benchmark_results"

# Test resolutions
RESOLUTIONS = [
    (512, 512),
    (768, 768),
    (1024, 1024),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
]


# =============================================================================
# System Information
# =============================================================================

def get_cpu_info() -> str:
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":")[1].strip()
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


def get_gpu_info() -> str:
    if not torch.cuda.is_available():
        return "No CUDA GPU available"
    try:
        return torch.cuda.get_device_name(0)
    except Exception:
        return "Unknown GPU"


def get_system_info() -> Dict[str, str]:
    info = {
        "CPU": get_cpu_info(),
        "GPU": get_gpu_info(),
        "Python": platform.python_version(),
        "PyTorch": torch.__version__,
        "TorchJPEG": torchjpeg.__version__,
        "CUDA": torch.version.cuda if torch.cuda.is_available() else "N/A",
    }
    return info


# =============================================================================
# Create test tensors (simulating ML model output)
# =============================================================================

def create_test_tensor(height: int, width: int, device: str = "cuda", dtype=torch.bfloat16) -> torch.Tensor:
    """Create a CHW tensor in [0, 1] range, simulating model output."""
    # Create a colorful gradient image
    tensor = torch.zeros(3, height, width, device=device, dtype=torch.float32)
    
    # Red channel: horizontal gradient
    tensor[0] = torch.linspace(0, 1, width, device=device).unsqueeze(0).expand(height, -1)
    # Green channel: vertical gradient  
    tensor[1] = torch.linspace(0, 1, height, device=device).unsqueeze(1).expand(-1, width)
    # Blue channel: diagonal pattern
    tensor[2] = 0.5
    
    return tensor.to(dtype)


# =============================================================================
# Encoding Methods - All start from CHW bfloat16 CUDA tensor
# =============================================================================

def encode_pil(tensor: torch.Tensor, quality: int) -> bytes:
    """PIL encoding: GPU bfloat16 CHW -> CPU uint8 HWC -> PIL -> JPEG bytes"""
    # Convert to float32, scale to [0, 255], move to CPU, convert to uint8
    img = tensor.float().mul(255).clamp(0, 255).byte()
    img = img.permute(1, 2, 0).cpu().numpy()
    
    # Encode with PIL
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def encode_opencv(tensor: torch.Tensor, quality: int) -> bytes:
    """OpenCV encoding: GPU bfloat16 CHW -> CPU uint8 HWC BGR -> OpenCV -> JPEG bytes"""
    # Convert to float32, scale to [0, 255], move to CPU, convert to uint8
    img = tensor.float().mul(255).clamp(0, 255).byte()
    img = img.permute(1, 2, 0).cpu().numpy()
    
    # Convert RGB to BGR for OpenCV
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    # Encode with OpenCV
    _, jpeg_bytes = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return jpeg_bytes.tobytes()


def encode_turbojpeg(jpeg: JPEG, tensor: torch.Tensor, quality: int) -> bytes:
    """TurboJPEG encoding: GPU bfloat16 CHW -> CPU uint8 HWC -> TurboJPEG -> JPEG bytes"""
    # Convert to float32, scale to [0, 255], move to CPU, convert to uint8
    img = tensor.float().mul(255).clamp(0, 255).byte()
    img = img.permute(1, 2, 0).cpu().numpy()
    
    # Encode with TurboJPEG
    return jpeg.encode(img, quality=quality, pixel_format=TJPF_RGB)


def encode_nvjpeg(jpeg: JPEG, tensor: torch.Tensor, quality: int) -> bytes:
    """nvJPEG encoding: GPU bfloat16 CHW -> nvJPEG (handles conversion internally) -> JPEG bytes
    
    NOTE: The underlying C++ code now performs optimized GPU-side preprocessing:
    - All dtype conversion (bfloat16 -> float32 -> uint8) happens on GPU
    - CHW -> HWC permutation on GPU
    - RGB -> BGR conversion on GPU
    - Direct GPU buffer pass to nvJPEG (no CPU round-trip)
    """
    # nvJPEG can take CHW float tensor directly (including bfloat16!)
    # The C++ code handles all conversion on GPU now
    return jpeg.encode(tensor, quality=quality, pixel_format=TJPF_RGB)


def encode_turbojpeg_optimized(jpeg: JPEG, tensor: torch.Tensor, quality: int) -> bytes:
    """TurboJPEG with optimized GPU->CPU transfer using pinned memory."""
    # Use contiguous tensor and pin memory for faster transfer
    img = tensor.float().mul(255).clamp(0, 255).byte()
    img = img.permute(1, 2, 0).contiguous()
    
    # Transfer to pinned memory then to numpy
    img_cpu = img.cpu().numpy()
    
    return jpeg.encode(img_cpu, quality=quality, pixel_format=TJPF_RGB)


def encode_nvjpeg_optimized(jpeg: JPEG, tensor: torch.Tensor, quality: int) -> bytes:
    """nvJPEG with tensor already on GPU - minimal conversion.
    
    This is now effectively the same as encode_nvjpeg since the C++ code
    handles all preprocessing on GPU.
    """
    # Keep on GPU, the C++ code handles all conversion
    return jpeg.encode(tensor, quality=quality, pixel_format=TJPF_RGB)


def encode_torchjpeg_fast(torchjpeg_inst: TorchJPEG, tensor: torch.Tensor, quality: int) -> bytes:
    """TorchJPEG.encode_fast - optimized path for GPU tensors.
    
    Uses:
    - GPU-side preprocessing (all dtype/format conversion on GPU)
    - Direct nvJPEG encoding OR pinned memory transfer to TurboJPEG
    - Automatic backend selection
    """
    return torchjpeg_inst.encode_fast(tensor, quality=quality)


# =============================================================================
# Full pipeline: tensor -> JPEG -> base64 data URI
# =============================================================================

def encode_to_data_uri_pil(tensor: torch.Tensor, quality: int) -> str:
    """Full pipeline to base64 data URI using PIL."""
    jpeg_bytes = encode_pil(tensor, quality)
    b64 = base64.b64encode(jpeg_bytes).decode('ascii')
    return f"data:image/jpeg;base64,{b64}"


def encode_to_data_uri_opencv(tensor: torch.Tensor, quality: int) -> str:
    """Full pipeline to base64 data URI using OpenCV."""
    jpeg_bytes = encode_opencv(tensor, quality)
    b64 = base64.b64encode(jpeg_bytes).decode('ascii')
    return f"data:image/jpeg;base64,{b64}"


def encode_to_data_uri_turbojpeg(jpeg: JPEG, tensor: torch.Tensor, quality: int) -> str:
    """Full pipeline to base64 data URI using TurboJPEG."""
    jpeg_bytes = encode_turbojpeg(jpeg, tensor, quality)
    b64 = base64.b64encode(jpeg_bytes).decode('ascii')
    return f"data:image/jpeg;base64,{b64}"


def encode_to_data_uri_nvjpeg(jpeg: JPEG, tensor: torch.Tensor, quality: int) -> str:
    """Full pipeline to base64 data URI using nvJPEG."""
    jpeg_bytes = encode_nvjpeg(jpeg, tensor, quality)
    b64 = base64.b64encode(jpeg_bytes).decode('ascii')
    return f"data:image/jpeg;base64,{b64}"


# =============================================================================
# Benchmark Runner
# =============================================================================

def benchmark_method(name: str, func, iterations: int) -> Tuple[float, float, float]:
    """Run benchmark and return (median, min, max) in milliseconds."""
    times = []
    
    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _ = func()
        torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    return np.median(times), np.min(times), np.max(times)


def run_benchmarks():
    """Run all benchmarks."""
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    
    print("=" * 70)
    print("End-to-End Benchmark: CHW bfloat16 CUDA tensor → JPEG bytes")
    print("=" * 70)
    print()
    
    # System info
    system_info = get_system_info()
    print("System Information:")
    for key, value in system_info.items():
        print(f"  {key}: {value}")
    print()
    
    # Initialize codecs
    jpeg_cpu = JPEG(device="cpu")
    torchjpeg_smart = TorchJPEG()  # Smart codec for encode_fast testing
    
    gpu_available = False
    jpeg_gpu = None
    try:
        jpeg_gpu = JPEG(device="cuda")
        gpu_available = True
        print("nvJPEG: Available")
    except RuntimeError as e:
        print(f"nvJPEG: Not available ({e})")
    print()
    
    # Results storage
    results = {
        "PIL": [],
        "OpenCV": [],
        "TurboJPEG (CPU)": [],
    }
    if gpu_available:
        results["nvJPEG (GPU)"] = []
        results["TorchJPEG.fast"] = []
    
    results_with_base64 = {
        "PIL + base64": [],
        "OpenCV + base64": [],
        "TurboJPEG + base64": [],
    }
    if gpu_available:
        results_with_base64["nvJPEG + base64"] = []
    
    resolution_labels = []
    
    print(f"Benchmark config: {WARMUP_ITERATIONS} warmup, {BENCHMARK_ITERATIONS} timed iterations")
    print(f"Input: CHW bfloat16 CUDA tensor in [0, 1] range")
    print(f"Output: JPEG bytes (quality={JPEG_QUALITY})")
    print()
    
    for width, height in RESOLUTIONS:
        resolution_label = f"{width}x{height}"
        resolution_labels.append(resolution_label)
        megapixels = width * height / 1e6
        
        print(f"\n{'='*70}")
        print(f"Resolution: {resolution_label} ({megapixels:.2f} MP)")
        print(f"{'='*70}")
        
        # Create test tensor
        tensor = create_test_tensor(height, width, device="cuda", dtype=torch.bfloat16)
        print(f"Input tensor: {tensor.shape}, {tensor.dtype}, {tensor.device}")
        
        # Warmup
        print(f"\nWarmup ({WARMUP_ITERATIONS} iterations)...")
        for _ in range(WARMUP_ITERATIONS):
            _ = encode_pil(tensor, JPEG_QUALITY)
            _ = encode_opencv(tensor, JPEG_QUALITY)
            _ = encode_turbojpeg(jpeg_cpu, tensor, JPEG_QUALITY)
            if gpu_available:
                _ = encode_nvjpeg(jpeg_gpu, tensor, JPEG_QUALITY)
        
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        # Benchmark: JPEG encoding only
        print(f"\nJPEG Encoding ({BENCHMARK_ITERATIONS} iterations):")
        print("-" * 50)
        
        # PIL
        median, min_t, max_t = benchmark_method(
            "PIL",
            lambda: encode_pil(tensor, JPEG_QUALITY),
            BENCHMARK_ITERATIONS
        )
        results["PIL"].append(median)
        print(f"  PIL:              {median:7.3f} ms (min={min_t:.3f}, max={max_t:.3f})")
        
        # OpenCV
        median, min_t, max_t = benchmark_method(
            "OpenCV",
            lambda: encode_opencv(tensor, JPEG_QUALITY),
            BENCHMARK_ITERATIONS
        )
        results["OpenCV"].append(median)
        print(f"  OpenCV:           {median:7.3f} ms (min={min_t:.3f}, max={max_t:.3f})")
        
        # TurboJPEG
        median, min_t, max_t = benchmark_method(
            "TurboJPEG",
            lambda: encode_turbojpeg(jpeg_cpu, tensor, JPEG_QUALITY),
            BENCHMARK_ITERATIONS
        )
        results["TurboJPEG (CPU)"].append(median)
        print(f"  TurboJPEG (CPU):  {median:7.3f} ms (min={min_t:.3f}, max={max_t:.3f})")
        
        # nvJPEG
        if gpu_available:
            median, min_t, max_t = benchmark_method(
                "nvJPEG",
                lambda: encode_nvjpeg(jpeg_gpu, tensor, JPEG_QUALITY),
                BENCHMARK_ITERATIONS
            )
            results["nvJPEG (GPU)"].append(median)
            print(f"  nvJPEG (GPU):     {median:7.3f} ms (min={min_t:.3f}, max={max_t:.3f})")
            
            # TorchJPEG.encode_fast
            median, min_t, max_t = benchmark_method(
                "TorchJPEG.fast",
                lambda: encode_torchjpeg_fast(torchjpeg_smart, tensor, JPEG_QUALITY),
                BENCHMARK_ITERATIONS
            )
            results["TorchJPEG.fast"].append(median)
            print(f"  TorchJPEG.fast:   {median:7.3f} ms (min={min_t:.3f}, max={max_t:.3f})")
        
        # Benchmark: Full pipeline with base64
        print(f"\nFull Pipeline (JPEG + base64 encoding):")
        print("-" * 50)
        
        # PIL + base64
        median, min_t, max_t = benchmark_method(
            "PIL + base64",
            lambda: encode_to_data_uri_pil(tensor, JPEG_QUALITY),
            BENCHMARK_ITERATIONS
        )
        results_with_base64["PIL + base64"].append(median)
        print(f"  PIL + base64:              {median:7.3f} ms")
        
        # OpenCV + base64
        median, min_t, max_t = benchmark_method(
            "OpenCV + base64",
            lambda: encode_to_data_uri_opencv(tensor, JPEG_QUALITY),
            BENCHMARK_ITERATIONS
        )
        results_with_base64["OpenCV + base64"].append(median)
        print(f"  OpenCV + base64:           {median:7.3f} ms")
        
        # TurboJPEG + base64
        median, min_t, max_t = benchmark_method(
            "TurboJPEG + base64",
            lambda: encode_to_data_uri_turbojpeg(jpeg_cpu, tensor, JPEG_QUALITY),
            BENCHMARK_ITERATIONS
        )
        results_with_base64["TurboJPEG + base64"].append(median)
        print(f"  TurboJPEG + base64:        {median:7.3f} ms")
        
        # nvJPEG + base64
        if gpu_available:
            median, min_t, max_t = benchmark_method(
                "nvJPEG + base64",
                lambda: encode_to_data_uri_nvjpeg(jpeg_gpu, tensor, JPEG_QUALITY),
                BENCHMARK_ITERATIONS
            )
            results_with_base64["nvJPEG + base64"].append(median)
            print(f"  nvJPEG + base64:           {median:7.3f} ms")
        
        # Show output size
        jpeg_bytes = encode_turbojpeg(jpeg_cpu, tensor, JPEG_QUALITY)
        data_uri = encode_to_data_uri_turbojpeg(jpeg_cpu, tensor, JPEG_QUALITY)
        print(f"\n  Output sizes: JPEG={len(jpeg_bytes)/1024:.1f} KB, Data URI={len(data_uri)/1024:.1f} KB")
        
        # Clean up
        del tensor
        gc.collect()
        torch.cuda.empty_cache()
    
    return results, results_with_base64, resolution_labels, system_info


def create_plot(results, results_with_base64, resolution_labels, system_info):
    """Create visualization."""
    
    fig = plt.figure(figsize=(16, 14))
    plt.style.use('dark_background')
    fig.patch.set_facecolor('#1a1a2e')
    
    colors = {
        "PIL": "#e74c3c",
        "OpenCV": "#3498db",
        "TurboJPEG (CPU)": "#2ecc71",
        "nvJPEG (GPU)": "#9b59b6",
        "TorchJPEG.fast": "#f39c12",
        "PIL + base64": "#e74c3c",
        "OpenCV + base64": "#3498db",
        "TurboJPEG + base64": "#2ecc71",
        "nvJPEG + base64": "#9b59b6",
    }
    
    gs = fig.add_gridspec(3, 1, height_ratios=[0.12, 1, 1], hspace=0.25)
    
    # System info panel
    ax_info = fig.add_subplot(gs[0])
    ax_info.axis('off')
    
    info_text = (
        f"CPU: {system_info['CPU']}  |  GPU: {system_info['GPU']}  |  "
        f"PyTorch {system_info['PyTorch']}  |  CUDA {system_info['CUDA']}\n"
        f"Input: CHW bfloat16 CUDA tensor [0,1] → JPEG bytes (quality={JPEG_QUALITY})  |  "
        f"{BENCHMARK_ITERATIONS} iterations, median latency"
    )
    
    ax_info.text(
        0.5, 0.5, info_text,
        transform=ax_info.transAxes,
        fontsize=10,
        verticalalignment='center',
        horizontalalignment='center',
        fontfamily='monospace',
        color='#ecf0f1',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#16213e', edgecolor='#0f3460', alpha=0.9)
    )
    
    # JPEG encoding plot
    ax1 = fig.add_subplot(gs[1])
    ax1.set_facecolor('#16213e')
    
    x = np.arange(len(resolution_labels))
    width = 0.2
    multiplier = 0
    
    for method, times in results.items():
        offset = width * multiplier
        bars = ax1.bar(x + offset, times, width, label=method, color=colors[method], alpha=0.85)
        for bar, val in zip(bars, times):
            ax1.annotate(
                f'{val:.1f}',
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=7,
                color='#ecf0f1',
                rotation=45
            )
        multiplier += 1
    
    ax1.set_ylabel('Latency (ms)', fontsize=12, color='#ecf0f1')
    ax1.set_xlabel('Resolution', fontsize=12, color='#ecf0f1')
    ax1.set_title('JPEG Encoding: CHW bfloat16 CUDA → JPEG bytes', fontsize=14, fontweight='bold', color='#ecf0f1', pad=10)
    ax1.set_xticks(x + width * (len(results) - 1) / 2)
    ax1.set_xticklabels(resolution_labels, fontsize=10, color='#ecf0f1')
    ax1.legend(loc='upper left', fontsize=9, facecolor='#16213e', edgecolor='#0f3460')
    ax1.tick_params(colors='#ecf0f1')
    ax1.grid(axis='y', alpha=0.3, color='#0f3460')
    for spine in ax1.spines.values():
        spine.set_color('#0f3460')
    
    # Full pipeline plot
    ax2 = fig.add_subplot(gs[2])
    ax2.set_facecolor('#16213e')
    
    multiplier = 0
    for method, times in results_with_base64.items():
        offset = width * multiplier
        bars = ax2.bar(x + offset, times, width, label=method, color=colors[method], alpha=0.85)
        for bar, val in zip(bars, times):
            ax2.annotate(
                f'{val:.1f}',
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=7,
                color='#ecf0f1',
                rotation=45
            )
        multiplier += 1
    
    ax2.set_ylabel('Latency (ms)', fontsize=12, color='#ecf0f1')
    ax2.set_xlabel('Resolution', fontsize=12, color='#ecf0f1')
    ax2.set_title('Full Pipeline: CHW bfloat16 CUDA → base64 Data URI', fontsize=14, fontweight='bold', color='#ecf0f1', pad=10)
    ax2.set_xticks(x + width * (len(results_with_base64) - 1) / 2)
    ax2.set_xticklabels(resolution_labels, fontsize=10, color='#ecf0f1')
    ax2.legend(loc='upper left', fontsize=9, facecolor='#16213e', edgecolor='#0f3460')
    ax2.tick_params(colors='#ecf0f1')
    ax2.grid(axis='y', alpha=0.3, color='#0f3460')
    for spine in ax2.spines.values():
        spine.set_color('#0f3460')
    
    fig.suptitle(
        'TorchJPEG End-to-End Performance: bfloat16 CUDA → JPEG',
        fontsize=18,
        fontweight='bold',
        color='#ecf0f1',
        y=0.98
    )
    
    fig.text(
        0.5, 0.01,
        'Includes: dtype conversion (bf16→f32→u8) + GPU→CPU transfer + CHW→HWC permute + JPEG encoding | Lower is better',
        ha='center',
        fontsize=9,
        color='#7f8c8d',
        style='italic'
    )
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    
    output_path = OUTPUT_DIR / "benchmark_e2e.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")
    
    return fig


def print_summary(results, results_with_base64, resolution_labels):
    """Print summary table."""
    
    print("\n" + "=" * 70)
    print("SUMMARY: End-to-End Encoding from CHW bfloat16 CUDA tensor")
    print("=" * 70)
    
    print("\nJPEG Encoding Only (ms):")
    print("-" * 70)
    header = "Resolution".ljust(12) + "".join(m.ljust(18) for m in results.keys())
    print(header)
    for i, res in enumerate(resolution_labels):
        row = res.ljust(12)
        for method in results.keys():
            row += f"{results[method][i]:.2f}".ljust(18)
        print(row)
    
    print("\nFull Pipeline with base64 (ms):")
    print("-" * 70)
    header = "Resolution".ljust(12) + "".join(m.ljust(20) for m in results_with_base64.keys())
    print(header)
    for i, res in enumerate(resolution_labels):
        row = res.ljust(12)
        for method in results_with_base64.keys():
            row += f"{results_with_base64[method][i]:.2f}".ljust(20)
        print(row)
    
    # Find winner for each resolution
    print("\nFastest method per resolution:")
    print("-" * 70)
    for i, res in enumerate(resolution_labels):
        times = {m: results[m][i] for m in results.keys()}
        winner = min(times, key=times.get)
        print(f"  {res}: {winner} ({times[winner]:.2f} ms)")
    
    # Calculate average speedups
    print("\nAverage speedup vs PIL (JPEG encoding):")
    print("-" * 70)
    for method in results.keys():
        if method != "PIL":
            speedups = [results["PIL"][i] / results[method][i] for i in range(len(resolution_labels))]
            avg_speedup = np.mean(speedups)
            print(f"  {method}: {avg_speedup:.2f}x {'faster' if avg_speedup > 1 else 'slower'}")


def main():
    """Main entry point."""
    results, results_with_base64, resolution_labels, system_info = run_benchmarks()
    
    print_summary(results, results_with_base64, resolution_labels)
    
    print("\nGenerating plot...")
    create_plot(results, results_with_base64, resolution_labels, system_info)
    
    print("\n" + "=" * 70)
    print("Benchmark complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

