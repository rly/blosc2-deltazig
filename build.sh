#!/bin/bash
# Build c-blosc2 with the deltazig filter (and the optional fast narrow-block copy), the HDF5-Blosc2 filter plugin
# linked against it, and the b2chunk library that compresses and decompresses single chunks.
#
# Sources come from hdf5plugin at a pinned release, which vendors c-blosc2, the HDF5-Blosc2 filter and lz4, so the
# build matches what hdf5plugin itself ships apart from the two patches in patches/.
#
# Requirements: a C compiler, git, and HDF5, zstd and zlib headers and libraries under PREFIX (a conda environment
# with h5py from conda-forge provides all three).
#
# Usage: ./build.sh [PREFIX]    (PREFIX defaults to $CONDA_PREFIX)
set -euo pipefail

HDF5PLUGIN_TAG=v7.1.0  # vendors c-blosc2 3.3.2
REPO=$(cd "$(dirname "$0")" && pwd)
PREFIX=${1:-${CONDA_PREFIX:?set CONDA_PREFIX or pass the HDF5/zstd/zlib prefix}}
BUILD=$REPO/build
LIBDIR=$REPO/python/blosc2_deltazig/lib
mkdir -p "$BUILD" "$LIBDIR/plugin"

if [ ! -d "$BUILD/hdf5plugin" ]; then
  git clone -q --depth 1 --branch "$HDF5PLUGIN_TAG" https://github.com/silx-kit/hdf5plugin.git "$BUILD/hdf5plugin"
fi
rm -rf "$BUILD/c-blosc2" "$BUILD/HDF5-Blosc2" "$BUILD/obj"
cp -R "$BUILD/hdf5plugin/lib/c-blosc2" "$BUILD/c-blosc2"
cp -R "$BUILD/hdf5plugin/lib/HDF5-Blosc2" "$BUILD/HDF5-Blosc2"
cp -R "$REPO/src/deltazig" "$BUILD/c-blosc2/plugins/filters/deltazig"
(cd "$BUILD/c-blosc2" && for p in "$REPO"/patches/*.patch; do patch -s -p1 < "$p"; done)

case "$(uname -s)" in
  Darwin) SHLIB_EXT=dylib ;;
  *) SHLIB_EXT=so ;;
esac
case "$(uname -m)" in
  arm64|aarch64) SIMD="-DSHUFFLE_NEON_ENABLED=1 -flax-vector-conversions" ;;
  x86_64) SIMD="-DSHUFFLE_SSE2_ENABLED=1 -msse2" ;;  # SSE2 only; Blosc2's AVX2 shuffle kernels are not built
  *) SIMD="" ;;
esac

LZ4=$BUILD/hdf5plugin/lib/lz4-clib/lib
CFLAGS="-O3 -std=gnu99 -pthread -fPIC -DHAVE_PLUGINS=1 -DHAVE_ZSTD=1 -DHAVE_ZLIB=1 $SIMD"
INC="-I$BUILD/c-blosc2 -I$BUILD/c-blosc2/blosc -I$BUILD/c-blosc2/include -I$LZ4 -I$PREFIX/include"
mkdir -p "$BUILD/obj"
SRCS=$(ls "$BUILD"/c-blosc2/blosc/*.c
       find "$BUILD/c-blosc2/plugins" -name '*.c' ! -name 'test*' ! -name 'bench*' ! -path '*/zfp/*'
       echo "$LZ4/lz4.c" "$LZ4/lz4hc.c")
for f in $SRCS; do
  o=$BUILD/obj/$(echo "${f#$BUILD/}" | tr '/' '_' | sed 's/\.c$/.o/')
  cc $CFLAGS $INC -c "$f" -o "$o" &
done
wait
rm -f "$BUILD/libblosc2_deltazig.a"
ar rcs "$BUILD/libblosc2_deltazig.a" "$BUILD"/obj/*.o

LINK="-L$PREFIX/lib -lzstd -lz -Wl,-rpath,$PREFIX/lib"
cc -O3 -std=gnu99 -fPIC -shared $INC -I"$BUILD/HDF5-Blosc2/src" \
  "$BUILD/HDF5-Blosc2/src/blosc2_filter.c" "$BUILD/HDF5-Blosc2/src/blosc2_plugin.c" \
  "$BUILD/libblosc2_deltazig.a" -L"$PREFIX/lib" -lhdf5 $LINK \
  -o "$LIBDIR/plugin/libh5blosc2_deltazig.$SHLIB_EXT"
cc -O3 -std=gnu99 -fPIC -shared $INC "$REPO/src/b2chunk.c" "$BUILD/libblosc2_deltazig.a" $LINK \
  -o "$LIBDIR/libb2chunk.$SHLIB_EXT"
echo "Built $LIBDIR/plugin/libh5blosc2_deltazig.$SHLIB_EXT and $LIBDIR/libb2chunk.$SHLIB_EXT"
