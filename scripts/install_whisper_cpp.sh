#!/data/data/com.termux/files/usr/bin/bash
# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
#
# Builds whisper-cli (CPU) on this device. "amv-stt-install" downloads a finished one and is faster.
set -euo pipefail

VERSION="${WHISPER_CPP_VERSION:-v1.9.6}"
PREFIX="${PREFIX:-/data/data/com.termux/files/usr}"

pkg install -y cmake ninja git clang

BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/amv-stt-src.XXXXXXXX")"
trap 'rm -rf -- "$BUILD_DIR"' EXIT INT TERM HUP
git clone --quiet --depth 1 --branch "$VERSION" https://github.com/ggml-org/whisper.cpp.git "$BUILD_DIR/src"
cd "$BUILD_DIR/src"

# One complete program: libraries of other engines in $PREFIX/lib have the same names (libggml.so and others).
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF \
    -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF
cmake --build build --target whisper-cli -j4

build/bin/whisper-cli --help >/dev/null 2>&1 || { echo "[ERROR] The new whisper-cli does not run on this device." >&2; exit 1; }
mkdir -p "$PREFIX/bin"
install -m 0755 build/bin/whisper-cli "$PREFIX/bin/whisper-cli"
ln -sf "$PREFIX/bin/whisper-cli" "$PREFIX/bin/whisper-cpp"
echo "whisper.cpp $VERSION was built, runs on this device and is installed as $PREFIX/bin/whisper-cli"
