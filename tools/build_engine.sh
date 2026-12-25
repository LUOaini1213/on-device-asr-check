#!/usr/bin/env bash
# Build the speech engine of docs/live from the sources of sherpa-onnx 2.0.4 (Apache 2.0) with Emscripten 4.0.23.
# Runs on Linux; about 20 minutes with one thread, about 2 GB of disk.
#
#   bash tools/build_engine.sh /some/empty/folder /path/to/this/repository/docs/live/engine
#
# Two changes to the original build: the models are not packed into the program, the page fetches them when they are
# needed; and the file system of the program is made visible, so that the page can hand the files over.
set -euo pipefail
work=$1 out=$2
mkdir -p "$work" "$out" && cd "$work"
[ -d emsdk ] || git clone -q https://github.com/emscripten-core/emsdk.git
(cd emsdk && ./emsdk install 4.0.23 && ./emsdk activate 4.0.23)
source emsdk/emsdk_env.sh
[ -d sherpa-onnx ] || git clone -q --depth 1 --branch v2.0.4 https://github.com/k2-fsa/sherpa-onnx
cd sherpa-onnx
git checkout -q -- wasm build-wasm-simd-asr.sh
python3 - <<'P'
name = "wasm/asr/CMakeLists.txt"
s = open(name).read()
start = s.index('if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/encoder.onnx")')
s = s[:start] + s[s.index("endif()", start) + 7:]
for old, new in ((' "--preload-file ${CMAKE_CURRENT_SOURCE_DIR}/assets@. ")', ' "")'), ("'HEAPF64']", "'HEAPF64','FS']"),
                 ("INITIAL_MEMORY=512MB", "INITIAL_MEMORY=256MB")):
    assert old in s, old
    s = s.replace(old, new)
open(name, "w").write(s)
P
sed -i 's/^make -j2/make -j1 sherpa-onnx-wasm-main-asr/; s/^make install/true/; s/^ls -lh install.*/true/' build-wasm-simd-asr.sh
bash build-wasm-simd-asr.sh
cp build-wasm-simd-asr/bin/sherpa-onnx-wasm-main-asr.{js,wasm} wasm/asr/sherpa-onnx-asr.js "$out"
