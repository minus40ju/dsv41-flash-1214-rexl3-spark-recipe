#!/usr/bin/env bash
set -euo pipefail

# Build REXL3 v0.1.4 with fractional-bit (24/40/56) DeepSeek V4.1 1214 CUDA support on DGX Spark (GB10 / sm_121)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PATCH_FILE="$REPO_ROOT/patches/rexl3-v0.1.4-dsv41-1214-fractional-k.patch"
WORK_DIR="${WORK_DIR:-$PWD/rexl3-1214-build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
JOBS="${JOBS:-6}"

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

export CARGO_HOME="$WORK_DIR/cargo"
export RUSTUP_HOME="$WORK_DIR/rustup"
export CUDA_HOME
export PATH="$CARGO_HOME/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export REXL3_CUDA_ARCH="${REXL3_CUDA_ARCH:-sm_121}"

if [ ! -f "$WORK_DIR/src/Cargo.lock" ]; then
    echo "==> Downloading REXL3 v0.1.4 source..."
    curl -fsSL "https://github.com/REXL3/REXL3/archive/refs/tags/v0.1.4.tar.gz" -o "$WORK_DIR/rexl3-v0.1.4.tar.gz"
    mkdir -p "$WORK_DIR/src"
    tar -xzf "$WORK_DIR/rexl3-v0.1.4.tar.gz" --strip-components=1 -C "$WORK_DIR/src"
fi

if [ ! -f "$CARGO_HOME/bin/cargo" ]; then
    echo "==> Installing Rust 1.89.0 toolchain..."
    url="https://static.rust-lang.org/rustup/dist/aarch64-unknown-linux-gnu/rustup-init"
    curl -fsSL "$url" -o "$WORK_DIR/rustup-init"
    curl -fsSL "$url.sha256" -o "$WORK_DIR/rustup-init.sha256"
    (cd "$WORK_DIR" && sha256sum -c rustup-init.sha256)
    chmod u+x "$WORK_DIR/rustup-init"
    "$WORK_DIR/rustup-init" -y --no-modify-path --profile minimal --default-toolchain 1.89.0
fi

cd "$WORK_DIR/src"

if ! patch -p1 --dry-run -R < "$PATCH_FILE" >/dev/null 2>&1; then
    echo "==> Applying fractional-bit patch..."
    patch -p1 < "$PATCH_FILE"
else
    echo "==> Fractional-bit patch already applied."
fi

export REXL3_COMMIT
REXL3_COMMIT="$(find crates -name '*.rs' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-40)"
echo "==> Building rexl3-serve (REXL3_CUDA_ARCH=$REXL3_CUDA_ARCH, REXL3_COMMIT=$REXL3_COMMIT)..."
cargo +1.89.0 build -j "$JOBS" --locked --release -p gb-server --bin rexl3-serve

echo "==> Running mixed1214 CUDA kernel accuracy check..."
cargo +1.89.0 test -j "$JOBS" --locked --release -p gb-cuda --test mixed1214 -- --nocapture

echo "==> Done! Binary ready at:"
echo "    $WORK_DIR/src/target/release/rexl3-serve"
