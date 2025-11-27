# TorchJPEG Makefile
# Build unified JPEG encoding/decoding library with CPU and GPU support

PYTHON ?= python3
CUDA_PATH ?= /usr/local/cuda

.PHONY: all build wheel bundle bundle-cpu clean test help install dev-install

all: wheel

help:
	@echo "TorchJPEG build targets:"
	@echo "  make build       - Build the package in-place"
	@echo "  make wheel       - Build a wheel package"
	@echo "  make bundle      - Build wheel with bundled libraries (CPU + GPU)"
	@echo "  make bundle-cpu  - Build wheel with only CPU libraries (no CUDA)"
	@echo "  make test        - Run tests"
	@echo "  make clean       - Clean build artifacts"
	@echo "  make install     - Install the package"
	@echo "  make dev-install - Install in development mode"

build:
	$(PYTHON) setup.py build_ext --inplace

wheel:
	$(PYTHON) -m build --wheel $(WHEEL_BUILD_ARGS)

bundle: wheel
	@echo "Bundling libraries into wheel..."
	@for whl in dist/*.whl; do \
		$(PYTHON) bundle_libs.py "$$whl" -o dist/; \
	done
	@echo "Done! Bundled wheel is in dist/"

bundle-cpu: wheel
	@echo "Bundling CPU libraries only into wheel..."
	@for whl in dist/*.whl; do \
		$(PYTHON) bundle_libs.py "$$whl" -o dist/ --no-cuda; \
	done
	@echo "Done! CPU-only bundled wheel is in dist/"

test: build
	@echo "Running import test..."
	$(PYTHON) -c "from torchjpeg import JPEG; print('Import successful:', JPEG())"
	@echo ""
	@echo "Running basic encode/decode test..."
	$(PYTHON) -c "\
from torchjpeg import JPEG, TJPF_RGB; \
import torch; \
jpeg = JPEG(); \
print(f'Using backend: {jpeg}'); \
img = torch.zeros((100, 100, 3), dtype=torch.uint8); \
img[:, :, 0] = 255; \
encoded = jpeg.encode(img, pixel_format=TJPF_RGB); \
decoded = jpeg.decode(encoded, pixel_format=TJPF_RGB); \
print(f'Encoded size: {len(encoded)} bytes'); \
print(f'Decoded shape: {decoded.shape}, dtype: {decoded.dtype}'); \
assert isinstance(decoded, torch.Tensor), 'Expected torch.Tensor'; \
print('All tests passed!');"

test-cpu:
	@echo "Testing CPU backend..."
	$(PYTHON) -c "\
from torchjpeg import JPEG, TJPF_RGB; \
import torch; \
jpeg = JPEG(device='cpu'); \
print(f'Using backend: {jpeg}'); \
img = torch.zeros((100, 100, 3), dtype=torch.uint8); \
img[:, :, 0] = 255; \
encoded = jpeg.encode(img, pixel_format=TJPF_RGB); \
decoded = jpeg.decode(encoded, pixel_format=TJPF_RGB); \
print(f'Encoded size: {len(encoded)} bytes'); \
print(f'Decoded shape: {decoded.shape}'); \
print('CPU backend test passed!');"

test-gpu:
	@echo "Testing GPU backend..."
	$(PYTHON) -c "\
from torchjpeg import JPEG, TJPF_RGB; \
import torch; \
jpeg = JPEG(device='cuda'); \
print(f'Using backend: {jpeg}'); \
img = torch.zeros((3, 100, 100), dtype=torch.float32); \
img[0, :, :] = 1.0; \
encoded = jpeg.encode(img, pixel_format=TJPF_RGB); \
decoded = jpeg.decode(encoded, pixel_format=TJPF_RGB); \
print(f'Encoded size: {len(encoded)} bytes'); \
print(f'Decoded shape: {decoded.shape}'); \
print('GPU backend test passed!');"

clean:
	rm -rf build/ dist/ *.egg-info/ __pycache__/
	rm -rf torchjpeg_libs/
	rm -f *.so _torchjpeg*.so
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

install:
	$(PYTHON) -m pip install .

dev-install:
	$(PYTHON) -m pip install -e .

# Install dependencies for building
install-deps:
	$(PYTHON) -m pip install build wheel numpy torch

# Install patchelf if needed for bundling on Linux
install-patchelf:
	@which patchelf > /dev/null 2>&1 || (echo "Installing patchelf..." && sudo apt-get install -y patchelf)

# Install libjpeg-turbo (Debian/Ubuntu)
install-turbojpeg:
	sudo apt-get install -y libturbojpeg0-dev

# Format code
format:
	$(PYTHON) -m black torchjpeg/ setup.py bundle_libs.py
	$(PYTHON) -m isort torchjpeg/ setup.py bundle_libs.py

# Lint code
lint:
	$(PYTHON) -m flake8 torchjpeg/ setup.py bundle_libs.py
	$(PYTHON) -m mypy torchjpeg/ --ignore-missing-imports

