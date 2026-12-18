"""Write HDF5 datasets compressed with Blosc2 and the deltazz filter, and read them through h5py.

The filter replaces each value with its difference from the value one step back along the first axis of its Blosc2
block, then zigzag-encodes the difference. For a (time, channels) recording stored in blocks that span all channels,
that is each channel's difference from its previous sample. A byte shuffle and zstd then store the small differences
compactly.

Reading: set the environment variable HDF5_PLUGIN_PATH to :data:`PLUGIN_DIR` before h5py first uses a Blosc2
dataset, and do not import hdf5plugin in the same process, so that HDF5 loads this build of the Blosc2 filter, which
knows the deltazz filter. :func:`use_plugin` does the first part.

Writing: :func:`write_dataset` compresses each chunk with the bundled encoder and stores it with a direct chunk write,
because the HDF5-Blosc2 filter's own settings cannot name extra Blosc2 filters or a block shape.

The deltazz filter ID (37) is not registered with the Blosc project. Files written with it can only be read with
this build and are meant for benchmarking.
"""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np

__all__ = ["PLUGIN_DIR", "CHUNK_LIB", "BLOSC2_HDF5_FILTER_ID", "Codec", "Filter", "use_plugin", "encode_chunk",
           "decode_chunk", "decode_slice", "default_blocks", "stored_blocks", "write_dataset"]

_LIB = Path(__file__).parent / "lib"
_EXT = "dylib" if sys.platform == "darwin" else "so"
PLUGIN_DIR = _LIB / "plugin"
CHUNK_LIB = _LIB / f"libb2chunk.{_EXT}"
BLOSC2_HDF5_FILTER_ID = 32026


class Codec:
    BLOSCLZ, LZ4, LZ4HC, ZLIB, ZSTD = 0, 1, 2, 4, 5


class Filter:
    NOFILTER, SHUFFLE, BITSHUFFLE, DELTA, TRUNC_PREC = 0, 1, 2, 3, 4
    BYTEDELTA = 35
    DELTAZZ = 37


def use_plugin():
    """Point HDF5 at this build's Blosc2 filter. Call before h5py first reads or writes a Blosc2 dataset."""
    if "hdf5plugin" in sys.modules:
        raise RuntimeError("hdf5plugin is imported, so HDF5 would use its Blosc2 filter, which lacks deltazz")
    os.environ["HDF5_PLUGIN_PATH"] = str(PLUGIN_DIR)


_lib = None


def _chunk_lib():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(str(CHUNK_LIB))
        P = ctypes.c_void_p
        lib.b2enc.restype = ctypes.c_int64
        lib.b2enc.argtypes = [P, ctypes.c_int64, ctypes.c_int8, P, P, ctypes.c_int32, P, P, ctypes.c_uint8,
                              ctypes.c_uint8, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8))]
        lib.b2enc_free.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        lib.b2dec.restype = ctypes.c_int64
        lib.b2dec.argtypes = [ctypes.c_char_p, ctypes.c_int64, P, ctypes.c_int64]
        lib.b2slice.restype = ctypes.c_int64
        lib.b2slice.argtypes = [ctypes.c_char_p, ctypes.c_int64, P, P, P, ctypes.c_int64]
        lib.b2blocks.restype = ctypes.c_int
        lib.b2blocks.argtypes = [ctypes.c_char_p, ctypes.c_int64, P]
        lib.b2default_blocks.restype = ctypes.c_int
        lib.b2default_blocks.argtypes = [ctypes.c_int, P, ctypes.c_int32, ctypes.c_int, ctypes.c_int, P]
        _lib = lib
    return _lib


def encode_chunk(chunk, blocks, filters=(Filter.DELTAZZ, Filter.SHUFFLE), filters_meta=None, codec=Codec.ZSTD,
                 clevel=1):
    """Compress one chunk into a Blosc2 B2ND frame, the form the HDF5-Blosc2 filter stores, single-threaded.

    blocks is the Blosc2 block shape; filters (at most 6) run in order before the codec.
    """
    chunk = np.ascontiguousarray(chunk)
    if len(blocks) != chunk.ndim:
        raise ValueError("blocks must have one entry per chunk dimension")
    if len(filters) > 6:
        raise ValueError("Blosc2 allows at most 6 filters")
    shape = np.array(chunk.shape, dtype=np.int64)
    bs = np.array(blocks, dtype=np.int32)
    f = np.zeros(6, np.uint8)
    f[:len(filters)] = filters
    m = np.zeros(6, np.uint8)
    if filters_meta is not None:
        m[:len(filters_meta)] = filters_meta
    out = ctypes.POINTER(ctypes.c_uint8)()
    lib = _chunk_lib()
    n = lib.b2enc(chunk.ctypes.data, chunk.nbytes, chunk.ndim, shape.ctypes.data, bs.ctypes.data,
                  chunk.dtype.itemsize, f.ctypes.data, m.ctypes.data, codec, clevel, ctypes.byref(out))
    if n <= 0:
        raise RuntimeError("Blosc2 encoding failed")
    try:
        return ctypes.string_at(out, n)
    finally:
        lib.b2enc_free(out)


def decode_chunk(buf, shape, dtype):
    """Decompress one B2ND frame through the calls the HDF5-Blosc2 filter makes when it reads a chunk.

    The fast narrow-block copy applies when the environment variable B2ND_FAST_NARROW_COPY is 1 at the time of the
    call."""
    out = np.empty(shape, dtype=dtype)
    n = _chunk_lib().b2dec(buf, len(buf), out.ctypes.data, out.nbytes)
    if n != out.nbytes:
        raise RuntimeError("Blosc2 decoding failed")
    return out


def decode_slice(buf, start, stop, dtype):
    """Decompress the region [start, stop) of one B2ND frame, from only the Blosc2 blocks that overlap it."""
    lo = np.array(start, np.int64)
    hi = np.array(stop, np.int64)
    out = np.empty(tuple(hi - lo), dtype=dtype)
    n = _chunk_lib().b2slice(buf, len(buf), lo.ctypes.data, hi.ctypes.data, out.ctypes.data, out.nbytes)
    if n != out.nbytes:
        raise RuntimeError("Blosc2 decoding failed")
    return out


def stored_blocks(buf):
    """The block shape stored in a B2ND frame."""
    bs = np.zeros(8, np.int32)
    n = _chunk_lib().b2blocks(buf, len(buf), bs.ctypes.data)
    if n < 0:
        raise RuntimeError("not a B2ND frame")
    return tuple(int(b) for b in bs[:n])


def default_blocks(chunk_shape, dtype, codec=Codec.ZSTD, clevel=5):
    """The block shape the HDF5-Blosc2 filter chooses when it compresses a chunk of this shape itself."""
    cs = np.array(chunk_shape, np.int32)
    bs = np.zeros(len(cs), np.int32)
    if _chunk_lib().b2default_blocks(len(cs), cs.ctypes.data, np.dtype(dtype).itemsize, clevel, codec,
                                     bs.ctypes.data) < 0:
        raise RuntimeError("block shape computation failed")
    return tuple(int(b) for b in bs)


def write_dataset(group, name, data, chunks, blocks, filters=(Filter.DELTAZZ, Filter.SHUFFLE), filters_meta=None,
                  codec=Codec.ZSTD, clevel=1):
    """Create group[name] holding data, chunked as chunks, every chunk written directly in Blosc2 B2ND form.

    Edge chunks are padded with zeros to the full chunk shape, as the HDF5-Blosc2 filter expects.
    """
    data = np.asarray(data)
    d = group.create_dataset(name, shape=data.shape, dtype=data.dtype, chunks=tuple(chunks),
                             compression=BLOSC2_HDF5_FILTER_ID, compression_opts=(0, 0, 0, 0, clevel, 1, codec))
    grid = [range(0, s, c) for s, c in zip(data.shape, chunks)]
    for origin in np.stack(np.meshgrid(*grid, indexing="ij"), -1).reshape(-1, data.ndim):
        sl = tuple(slice(o, min(o + c, s)) for o, c, s in zip(origin, chunks, data.shape))
        part = data[sl]
        if part.shape != tuple(chunks):
            full = np.zeros(chunks, dtype=data.dtype)
            full[tuple(slice(0, p) for p in part.shape)] = part
            part = full
        d.id.write_direct_chunk(tuple(int(o) for o in origin),
                                encode_chunk(part, blocks, filters, filters_meta, codec, clevel))
    return d
