#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
TorchJPEG Benchmark Suite

Compares JPEG encode/decode performance across:
- PIL (Pillow)
- OpenCV (cv2)
- TorchJPEG CPU (TurboJPEG)
- TorchJPEG GPU (nvJPEG)

Tests various resolutions from 512x512 up to 4K (3840x2160).
"""

import gc
import io
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import warnings

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from PIL import Image

import torchjpeg
from torchjpeg import JPEG, TJPF_RGB, TJPF_BGR


# =============================================================================
# Configuration
# =============================================================================

# Number of warmup iterations (not counted)
WARMUP_ITERATIONS = 5

# Number of timed iterations
BENCHMARK_ITERATIONS = 50

# JPEG quality for encoding
JPEG_QUALITY = 85

# Test image directory
TEST_IMAGE_DIR = Path(__file__).parent / "test_images"

# Output directory for results
OUTPUT_DIR = Path(__file__).parent / "benchmark_results"


# =============================================================================
# System Information
# =============================================================================

def get_cpu_info() -> str:
    """Get CPU model name."""
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":")[1].strip()
        elif platform.system() == "Darwin":
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True
            )
            return result.stdout.strip()
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


def get_gpu_info() -> str:
    """Get GPU model name."""
    if not torch.cuda.is_available():
        return "No CUDA GPU available"
    try:
        return torch.cuda.get_device_name(0)
    except Exception:
        return "Unknown GPU"


def get_system_info() -> Dict[str, str]:
    """Get system information for benchmark context."""
    info = {
        "CPU": get_cpu_info(),
        "GPU": get_gpu_info(),
        "Python": platform.python_version(),
        "PyTorch": torch.__version__,
        "TorchJPEG": torchjpeg.__version__,
        "OpenCV": cv2.__version__,
        "PIL": Image.__version__,
        "OS": f"{platform.system()} {platform.release()}",
    }
    
    # Get RAM info
    try:
        if platform.system() == "Linux":
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if "MemTotal" in line:
                        mem_kb = int(line.split()[1])
                        info["RAM"] = f"{mem_kb / 1024 / 1024:.1f} GB"
                        break
    except Exception:
        pass
    
    return info


# =============================================================================
# Benchmark Functions
# =============================================================================

def benchmark_pil_decode(jpeg_bytes: bytes, iterations: int) -> float:
    """Benchmark PIL JPEG decoding."""
    times = []
    for _ in range(iterations):
        buf = io.BytesIO(jpeg_bytes)
        start = time.perf_counter()
        img = Image.open(buf)
        img.load()  # Force decode
        _ = np.array(img)  # Convert to numpy for fair comparison
        end = time.perf_counter()
        times.append(end - start)
    return np.median(times) * 1000  # Return median in ms


def benchmark_pil_encode(image_array: np.ndarray, quality: int, iterations: int) -> float:
    """Benchmark PIL JPEG encoding."""
    pil_img = Image.fromarray(image_array)
    times = []
    for _ in range(iterations):
        buf = io.BytesIO()
        start = time.perf_counter()
        pil_img.save(buf, format="JPEG", quality=quality)
        end = time.perf_counter()
        times.append(end - start)
    return np.median(times) * 1000


def benchmark_opencv_decode(jpeg_bytes: bytes, iterations: int) -> float:
    """Benchmark OpenCV JPEG decoding."""
    jpeg_array = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        _ = cv2.imdecode(jpeg_array, cv2.IMREAD_COLOR)
        end = time.perf_counter()
        times.append(end - start)
    return np.median(times) * 1000


def benchmark_opencv_encode(image_array: np.ndarray, quality: int, iterations: int) -> float:
    """Benchmark OpenCV JPEG encoding."""
    # OpenCV expects BGR
    bgr_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        _, _ = cv2.imencode(".jpg", bgr_array, encode_params)
        end = time.perf_counter()
        times.append(end - start)
    return np.median(times) * 1000


def benchmark_torchjpeg_cpu_decode(jpeg: JPEG, jpeg_bytes: bytes, iterations: int) -> float:
    """Benchmark TorchJPEG CPU decoding."""
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        _ = jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        end = time.perf_counter()
        times.append(end - start)
    return np.median(times) * 1000


def benchmark_torchjpeg_cpu_encode(jpeg: JPEG, image_array: np.ndarray, quality: int, iterations: int) -> float:
    """Benchmark TorchJPEG CPU encoding."""
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        _ = jpeg.encode(image_array, quality=quality, pixel_format=TJPF_RGB)
        end = time.perf_counter()
        times.append(end - start)
    return np.median(times) * 1000


def benchmark_torchjpeg_gpu_decode(jpeg: JPEG, jpeg_bytes: bytes, iterations: int) -> float:
    """Benchmark TorchJPEG GPU decoding."""
    # Warmup and sync
    torch.cuda.synchronize()
    
    times = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _ = jpeg.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=True)
        torch.cuda.synchronize()
        end = time.perf_counter()
        times.append(end - start)
    return np.median(times) * 1000


def benchmark_torchjpeg_gpu_encode(jpeg: JPEG, image_tensor: torch.Tensor, quality: int, iterations: int) -> float:
    """Benchmark TorchJPEG GPU encoding."""
    # Warmup and sync
    torch.cuda.synchronize()
    
    times = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _ = jpeg.encode(image_tensor, quality=quality, pixel_format=TJPF_RGB)
        torch.cuda.synchronize()
        end = time.perf_counter()
        times.append(end - start)
    return np.median(times) * 1000


# =============================================================================
# Main Benchmark Runner
# =============================================================================

def run_benchmarks() -> Tuple[Dict, Dict, List[str]]:
    """Run all benchmarks and return results."""
    
    # Discover test images
    image_files = sorted(TEST_IMAGE_DIR.glob("*.jpg"))
    if not image_files:
        raise RuntimeError(f"No test images found in {TEST_IMAGE_DIR}")
    
    # Parse resolutions and sort by pixel count
    resolutions = []
    for img_path in image_files:
        name = img_path.stem
        if "x" in name:
            w, h = map(int, name.split("x"))
            resolutions.append((w, h, img_path))
    
    resolutions.sort(key=lambda x: x[0] * x[1])
    
    print(f"Found {len(resolutions)} test images:")
    for w, h, path in resolutions:
        print(f"  {w}x{h} ({w*h/1e6:.2f} MP): {path.name}")
    print()
    
    # Initialize codecs
    print("Initializing codecs...")
    jpeg_cpu = JPEG(device="cpu")
    
    gpu_available = False
    jpeg_gpu = None
    try:
        jpeg_gpu = JPEG(device="cuda")
        gpu_available = True
        print("  GPU backend (nvJPEG): Available")
    except RuntimeError as e:
        print(f"  GPU backend (nvJPEG): Not available ({e})")
    
    # Results storage
    decode_results = {
        "PIL": [],
        "OpenCV": [],
        "TurboJPEG (CPU)": [],
    }
    encode_results = {
        "PIL": [],
        "OpenCV": [],
        "TurboJPEG (CPU)": [],
    }
    
    if gpu_available:
        decode_results["nvJPEG (GPU)"] = []
        encode_results["nvJPEG (GPU)"] = []
    
    resolution_labels = []
    
    # Run benchmarks for each resolution
    for w, h, img_path in resolutions:
        resolution_label = f"{w}x{h}"
        resolution_labels.append(resolution_label)
        print(f"\nBenchmarking {resolution_label}...")
        
        # Load image
        with open(img_path, "rb") as f:
            jpeg_bytes = f.read()
        
        # Decode to get numpy array (using TorchJPEG for consistency)
        image_array = jpeg_cpu.decode(jpeg_bytes, pixel_format=TJPF_RGB, as_tensor=False)
        
        # Create tensor for GPU tests
        if gpu_available:
            # CHW float tensor for GPU encoding
            image_tensor = torch.from_numpy(image_array.copy()).permute(2, 0, 1).float() / 255.0
        
        # Warmup
        print(f"  Warmup ({WARMUP_ITERATIONS} iterations)...")
        for _ in range(WARMUP_ITERATIONS):
            # PIL
            buf = io.BytesIO(jpeg_bytes)
            img = Image.open(buf)
            img.load()
            
            # OpenCV
            cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            
            # TorchJPEG CPU
            jpeg_cpu.decode(jpeg_bytes, pixel_format=TJPF_RGB)
            jpeg_cpu.encode(image_array, quality=JPEG_QUALITY, pixel_format=TJPF_RGB)
            
            # TorchJPEG GPU
            if gpu_available:
                jpeg_gpu.decode(jpeg_bytes, pixel_format=TJPF_RGB)
                jpeg_gpu.encode(image_tensor, quality=JPEG_QUALITY, pixel_format=TJPF_RGB)
        
        # Force GC before benchmarks
        gc.collect()
        if gpu_available:
            torch.cuda.empty_cache()
        
        # Decode benchmarks
        print(f"  Decode benchmarks ({BENCHMARK_ITERATIONS} iterations)...")
        
        pil_decode = benchmark_pil_decode(jpeg_bytes, BENCHMARK_ITERATIONS)
        decode_results["PIL"].append(pil_decode)
        print(f"    PIL:            {pil_decode:.3f} ms")
        
        opencv_decode = benchmark_opencv_decode(jpeg_bytes, BENCHMARK_ITERATIONS)
        decode_results["OpenCV"].append(opencv_decode)
        print(f"    OpenCV:         {opencv_decode:.3f} ms")
        
        tj_decode = benchmark_torchjpeg_cpu_decode(jpeg_cpu, jpeg_bytes, BENCHMARK_ITERATIONS)
        decode_results["TurboJPEG (CPU)"].append(tj_decode)
        print(f"    TurboJPEG:      {tj_decode:.3f} ms")
        
        if gpu_available:
            nv_decode = benchmark_torchjpeg_gpu_decode(jpeg_gpu, jpeg_bytes, BENCHMARK_ITERATIONS)
            decode_results["nvJPEG (GPU)"].append(nv_decode)
            print(f"    nvJPEG:         {nv_decode:.3f} ms")
        
        # Encode benchmarks
        print(f"  Encode benchmarks ({BENCHMARK_ITERATIONS} iterations)...")
        
        pil_encode = benchmark_pil_encode(image_array, JPEG_QUALITY, BENCHMARK_ITERATIONS)
        encode_results["PIL"].append(pil_encode)
        print(f"    PIL:            {pil_encode:.3f} ms")
        
        opencv_encode = benchmark_opencv_encode(image_array, JPEG_QUALITY, BENCHMARK_ITERATIONS)
        encode_results["OpenCV"].append(opencv_encode)
        print(f"    OpenCV:         {opencv_encode:.3f} ms")
        
        tj_encode = benchmark_torchjpeg_cpu_encode(jpeg_cpu, image_array, JPEG_QUALITY, BENCHMARK_ITERATIONS)
        encode_results["TurboJPEG (CPU)"].append(tj_encode)
        print(f"    TurboJPEG:      {tj_encode:.3f} ms")
        
        if gpu_available:
            nv_encode = benchmark_torchjpeg_gpu_encode(jpeg_gpu, image_tensor, JPEG_QUALITY, BENCHMARK_ITERATIONS)
            encode_results["nvJPEG (GPU)"].append(nv_encode)
            print(f"    nvJPEG:         {nv_encode:.3f} ms")
    
    return decode_results, encode_results, resolution_labels


def create_benchmark_plot(
    decode_results: Dict[str, List[float]],
    encode_results: Dict[str, List[float]],
    resolution_labels: List[str],
    system_info: Dict[str, str],
    output_path: Path,
):
    """Create and save benchmark visualization."""
    
    # Color scheme
    colors = {
        "PIL": "#e74c3c",           # Red
        "OpenCV": "#3498db",        # Blue
        "TurboJPEG (CPU)": "#2ecc71",  # Green
        "nvJPEG (GPU)": "#9b59b6",  # Purple
    }
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    
    # Use a dark background theme
    plt.style.use('dark_background')
    fig.patch.set_facecolor('#1a1a2e')
    
    # Grid spec for layout
    gs = fig.add_gridspec(3, 2, height_ratios=[0.15, 1, 1], hspace=0.25, wspace=0.15)
    
    # System info panel (top)
    ax_info = fig.add_subplot(gs[0, :])
    ax_info.axis('off')
    
    # Format system info text
    info_lines = [
        f"CPU: {system_info.get('CPU', 'Unknown')}",
        f"GPU: {system_info.get('GPU', 'Unknown')}",
        f"RAM: {system_info.get('RAM', 'Unknown')} | "
        f"Python {system_info.get('Python', '?')} | "
        f"PyTorch {system_info.get('PyTorch', '?')} | "
        f"TorchJPEG {system_info.get('TorchJPEG', '?')} | "
        f"OpenCV {system_info.get('OpenCV', '?')} | "
        f"Pillow {system_info.get('PIL', '?')}",
    ]
    
    info_text = "\n".join(info_lines)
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
    
    # Decode benchmark plot
    ax_decode = fig.add_subplot(gs[1, :])
    ax_decode.set_facecolor('#16213e')
    
    x = np.arange(len(resolution_labels))
    width = 0.18
    multiplier = 0
    
    for method, times in decode_results.items():
        offset = width * multiplier
        bars = ax_decode.bar(x + offset, times, width, label=method, color=colors[method], alpha=0.85)
        # Add value labels on bars
        for bar, val in zip(bars, times):
            height = bar.get_height()
            ax_decode.annotate(
                f'{val:.1f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=7,
                color='#ecf0f1',
                rotation=45
            )
        multiplier += 1
    
    ax_decode.set_ylabel('Latency (ms)', fontsize=12, color='#ecf0f1')
    ax_decode.set_xlabel('Resolution', fontsize=12, color='#ecf0f1')
    ax_decode.set_title('JPEG Decode Performance', fontsize=14, fontweight='bold', color='#ecf0f1', pad=10)
    ax_decode.set_xticks(x + width * (len(decode_results) - 1) / 2)
    ax_decode.set_xticklabels(resolution_labels, fontsize=10, color='#ecf0f1')
    ax_decode.legend(loc='upper left', fontsize=9, facecolor='#16213e', edgecolor='#0f3460')
    ax_decode.tick_params(colors='#ecf0f1')
    ax_decode.spines['bottom'].set_color('#0f3460')
    ax_decode.spines['top'].set_color('#0f3460')
    ax_decode.spines['left'].set_color('#0f3460')
    ax_decode.spines['right'].set_color('#0f3460')
    ax_decode.grid(axis='y', alpha=0.3, color='#0f3460')
    
    # Encode benchmark plot
    ax_encode = fig.add_subplot(gs[2, :])
    ax_encode.set_facecolor('#16213e')
    
    multiplier = 0
    for method, times in encode_results.items():
        offset = width * multiplier
        bars = ax_encode.bar(x + offset, times, width, label=method, color=colors[method], alpha=0.85)
        for bar, val in zip(bars, times):
            height = bar.get_height()
            ax_encode.annotate(
                f'{val:.1f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=7,
                color='#ecf0f1',
                rotation=45
            )
        multiplier += 1
    
    ax_encode.set_ylabel('Latency (ms)', fontsize=12, color='#ecf0f1')
    ax_encode.set_xlabel('Resolution', fontsize=12, color='#ecf0f1')
    ax_encode.set_title(f'JPEG Encode Performance (Quality={JPEG_QUALITY})', fontsize=14, fontweight='bold', color='#ecf0f1', pad=10)
    ax_encode.set_xticks(x + width * (len(encode_results) - 1) / 2)
    ax_encode.set_xticklabels(resolution_labels, fontsize=10, color='#ecf0f1')
    ax_encode.legend(loc='upper left', fontsize=9, facecolor='#16213e', edgecolor='#0f3460')
    ax_encode.tick_params(colors='#ecf0f1')
    ax_encode.spines['bottom'].set_color('#0f3460')
    ax_encode.spines['top'].set_color('#0f3460')
    ax_encode.spines['left'].set_color('#0f3460')
    ax_encode.spines['right'].set_color('#0f3460')
    ax_encode.grid(axis='y', alpha=0.3, color='#0f3460')
    
    # Add title
    fig.suptitle(
        'TorchJPEG Performance Benchmark',
        fontsize=18,
        fontweight='bold',
        color='#ecf0f1',
        y=0.98
    )
    
    # Add footer
    fig.text(
        0.5, 0.01,
        f'Benchmark: {BENCHMARK_ITERATIONS} iterations per test, median latency reported | Lower is better',
        ha='center',
        fontsize=9,
        color='#7f8c8d',
        style='italic'
    )
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    
    # Save figure
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
    print(f"\nBenchmark plot saved to: {output_path}")
    
    # Also save a summary table
    summary_path = output_path.with_suffix('.txt')
    with open(summary_path, 'w') as f:
        f.write("TorchJPEG Performance Benchmark Results\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("System Information:\n")
        f.write("-" * 40 + "\n")
        for key, value in system_info.items():
            f.write(f"  {key}: {value}\n")
        f.write("\n")
        
        f.write(f"Benchmark Configuration:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Warmup iterations: {WARMUP_ITERATIONS}\n")
        f.write(f"  Benchmark iterations: {BENCHMARK_ITERATIONS}\n")
        f.write(f"  JPEG quality: {JPEG_QUALITY}\n")
        f.write(f"  Metric: Median latency (ms)\n\n")
        
        f.write("DECODE Results (ms):\n")
        f.write("-" * 40 + "\n")
        header = "Resolution".ljust(12) + "".join(m.ljust(18) for m in decode_results.keys())
        f.write(header + "\n")
        for i, res in enumerate(resolution_labels):
            row = res.ljust(12)
            for method in decode_results.keys():
                row += f"{decode_results[method][i]:.3f}".ljust(18)
            f.write(row + "\n")
        f.write("\n")
        
        f.write("ENCODE Results (ms):\n")
        f.write("-" * 40 + "\n")
        header = "Resolution".ljust(12) + "".join(m.ljust(18) for m in encode_results.keys())
        f.write(header + "\n")
        for i, res in enumerate(resolution_labels):
            row = res.ljust(12)
            for method in encode_results.keys():
                row += f"{encode_results[method][i]:.3f}".ljust(18)
            f.write(row + "\n")
        
        # Calculate speedups vs PIL
        f.write("\n\nSpeedup vs PIL:\n")
        f.write("-" * 40 + "\n")
        
        f.write("\nDECODE Speedup:\n")
        for method in decode_results.keys():
            if method != "PIL":
                speedups = [decode_results["PIL"][i] / decode_results[method][i] 
                           for i in range(len(resolution_labels))]
                avg_speedup = np.mean(speedups)
                f.write(f"  {method}: {avg_speedup:.2f}x faster (avg)\n")
        
        f.write("\nENCODE Speedup:\n")
        for method in encode_results.keys():
            if method != "PIL":
                speedups = [encode_results["PIL"][i] / encode_results[method][i] 
                           for i in range(len(resolution_labels))]
                avg_speedup = np.mean(speedups)
                f.write(f"  {method}: {avg_speedup:.2f}x faster (avg)\n")
    
    print(f"Summary saved to: {summary_path}")
    
    return fig


def run_batch_benchmark(jpeg_cpu: JPEG, jpeg_gpu: Optional[JPEG], jpeg_bytes_list: List[bytes], iterations: int = 20):
    """Run batch decode benchmark to show GPU advantages."""
    print("\n" + "=" * 60)
    print("Batch Decode Benchmark (where GPU shines)")
    print("=" * 60)
    
    batch_sizes = [1, 4, 8, 16, 32]
    
    results = {"TurboJPEG (CPU)": [], "nvJPEG (GPU)": []}
    
    for batch_size in batch_sizes:
        if batch_size > len(jpeg_bytes_list):
            continue
            
        batch = jpeg_bytes_list[:batch_size]
        
        # CPU batch decode (sequential)
        times_cpu = []
        for _ in range(iterations):
            start = time.perf_counter()
            for jpeg_bytes in batch:
                _ = jpeg_cpu.decode(jpeg_bytes, pixel_format=TJPF_RGB)
            end = time.perf_counter()
            times_cpu.append(end - start)
        
        cpu_time = np.median(times_cpu) * 1000
        results["TurboJPEG (CPU)"].append(cpu_time)
        
        # GPU batch decode
        if jpeg_gpu:
            torch.cuda.synchronize()
            times_gpu = []
            for _ in range(iterations):
                torch.cuda.synchronize()
                start = time.perf_counter()
                for jpeg_bytes in batch:
                    _ = jpeg_gpu.decode(jpeg_bytes, pixel_format=TJPF_RGB)
                torch.cuda.synchronize()
                end = time.perf_counter()
                times_gpu.append(end - start)
            
            gpu_time = np.median(times_gpu) * 1000
            results["nvJPEG (GPU)"].append(gpu_time)
        
        print(f"  Batch size {batch_size}: CPU={cpu_time:.2f}ms", end="")
        if jpeg_gpu:
            print(f", GPU={gpu_time:.2f}ms, Speedup={cpu_time/gpu_time:.2f}x")
        else:
            print()
    
    return results, batch_sizes[:len(results["TurboJPEG (CPU)"])]


def main():
    """Main benchmark entry point."""
    print("=" * 60)
    print("TorchJPEG Performance Benchmark")
    print("=" * 60)
    print()
    
    # Get system info
    print("Collecting system information...")
    system_info = get_system_info()
    for key, value in system_info.items():
        print(f"  {key}: {value}")
    print()
    
    # Run benchmarks
    decode_results, encode_results, resolution_labels = run_benchmarks()
    
    # Create visualization
    print("\nGenerating benchmark plot...")
    output_path = OUTPUT_DIR / "benchmark_results.png"
    fig = create_benchmark_plot(
        decode_results,
        encode_results,
        resolution_labels,
        system_info,
        output_path
    )
    
    # Run batch benchmark to show where GPU excels
    # Load multiple images for batch testing
    image_files = sorted(TEST_IMAGE_DIR.glob("*.jpg"))
    jpeg_bytes_list = []
    for img_path in image_files:
        with open(img_path, "rb") as f:
            jpeg_bytes_list.append(f.read())
    
    # Duplicate to have enough for larger batches
    while len(jpeg_bytes_list) < 32:
        jpeg_bytes_list = jpeg_bytes_list + jpeg_bytes_list
    jpeg_bytes_list = jpeg_bytes_list[:32]
    
    jpeg_cpu = JPEG(device="cpu")
    try:
        jpeg_gpu = JPEG(device="cuda")
    except RuntimeError:
        jpeg_gpu = None
    
    batch_results, batch_sizes = run_batch_benchmark(jpeg_cpu, jpeg_gpu, jpeg_bytes_list)
    
    print("\n" + "=" * 60)
    print("Benchmark complete!")
    print("=" * 60)
    
    # Show plot if in interactive mode
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()

