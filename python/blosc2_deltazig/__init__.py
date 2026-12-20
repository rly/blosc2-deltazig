"""Write HDF5 datasets compressed with Blosc2 and the deltazig filter, and read them through h5py.

The filter replaces each value with its difference from the value one step back along the first axis of its Blosc2
block, then zigzag-encodes the difference. For a (time, channels) recording stored in blocks that span all channels,
that is each channel's difference from its previous sample. A byte shuffle and zstd then store the small differences
compactly. The filter's meta value (see :class:`Deltazig`) can add a transform across each row of differences, an
integer Haar transform or a running mean, which removes signals shared by channels.

Reading: set the environment variable HDF5_PLUGIN_PATH to :data:`PLUGIN_DIR` before h5py first uses a Blosc2
dataset, and do not import hdf5plugin in the same process, so that HDF5 loads this build of the Blosc2 filter, which
knows the deltazig filter. :func:`use_plugin` does the first part.

Writing: :func:`write_dataset` compresses each chunk with the bundled encoder and stores it with a direct chunk write,
because the HDF5-Blosc2 filter's own settings cannot name extra Blosc2 filters or a block shape.

The deltazig filter ID (37) is not registered with the Blosc project. Files written with it can only be read with
this build and are meant for benchmarking.
"""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np

__all__ = ["PLUGIN_DIR", "CHUNK_LIB", "BLOSC2_HDF5_FILTER_ID", "Codec", "Filter", "Deltazig", "ModeSampler",
           "use_plugin", "encode_chunk", "decode_chunk", "decode_slice", "default_blocks", "stored_blocks",
           "time_blocks", "write_dataset"]

_LIB = Path(__file__).parent / "lib"
_EXT = "dylib" if sys.platform == "darwin" else "so"
PLUGIN_DIR = _LIB / "plugin"
CHUNK_LIB = _LIB / f"libb2chunk.{_EXT}"
BLOSC2_HDF5_FILTER_ID = 32026
_B2ND_MAX_DIM = 16  # B2ND_MAX_DIM in c-blosc2's b2nd.h
_BLOSC2_MAXBLOCKSIZE = 536866816  # BLOSC2_MAXBLOCKSIZE in c-blosc2's blosc2.h


class Codec:
    BLOSCLZ, LZ4, LZ4HC, ZLIB, ZSTD = 0, 1, 2, 4, 5


class Filter:
    NOFILTER, SHUFFLE, BITSHUFFLE, DELTA, TRUNC_PREC = 0, 1, 2, 3, 4
    BYTEDELTA = 35
    DELTAZIG = 37


class Deltazig:
    """Meta values of the deltazig filter, given in ``filters_meta`` at the position of ``Filter.DELTAZIG``.

    TIME takes the difference along the first axis of each block. TIME_HAAR then applies an integer Haar transform
    across each row of differences (all elements of a block that share one index along the first axis), so that a
    signal shared by neighboring channels is stored once. It helps when neighboring channels carry a common signal, as
    in the LF band of Neuropixels recordings, and can lose a few percent otherwise. TIME_MEAN instead subtracts from
    each difference the mean of the differences before it in the row (a running mean, so that no mean is stored),
    which removes a signal shared by all channels. TIME_SLOT_MEAN keeps a separate running mean for each of 12 groups
    of channels, channel j belonging to group (j mod 24) // 2; for a Neuropixels 1.0 probe with its 384 channels in
    channel order, a group holds the channels that are sampled at the same moment. The mode is stored in each chunk,
    so a dataset can mix them.

    Two further values choose the mode while encoding. AUTO, accepted by :func:`encode_chunk` and
    :func:`write_dataset`, compresses each chunk with TIME and with TIME_HAAR and keeps the smaller, which doubles the
    encoding time. SAMPLED, accepted by :func:`write_dataset`, tries modes on some chunks only (see
    :class:`ModeSampler`).
    """
    TIME = 0
    TIME_HAAR = 1
    TIME_MEAN = 2
    TIME_SLOT_MEAN = 3
    AUTO = "auto"
    SAMPLED = "sampled"


def use_plugin():
    """Point HDF5 at this build's Blosc2 filter. Call before h5py first reads or writes a Blosc2 dataset."""
    if "hdf5plugin" in sys.modules:
        raise RuntimeError("hdf5plugin is imported, so HDF5 would use its Blosc2 filter, which lacks deltazig")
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


def _check_chunk(dtype, ndim, blocks):
    """Raise unless Blosc2 can compress chunks of this dtype and rank in blocks of this shape.

    The dtype must be numeric with 1, 2, 4 or 8 bytes per value, the typesizes that the deltazig filter supports. The
    rank must be 1 to B2ND_MAX_DIM, the size of the shape arrays in b2nd and in b2enc. Every block length must be an
    integer of at least 1, and a block must fit in BLOSC2_MAXBLOCKSIZE bytes.
    """
    dtype = np.dtype(dtype)
    if dtype.kind not in "biuf" or dtype.itemsize not in (1, 2, 4, 8):
        raise TypeError(f"chunks must have a numeric dtype of 1, 2, 4 or 8 bytes, not {dtype}")
    if not 1 <= ndim <= _B2ND_MAX_DIM:
        raise ValueError(f"chunks must have 1 to {_B2ND_MAX_DIM} dimensions, not {ndim}")
    if len(blocks) != ndim:
        raise ValueError("blocks must have one entry per chunk dimension")
    if not all(isinstance(b, (int, np.integer)) and not isinstance(b, bool) and b >= 1 for b in blocks):
        raise ValueError(f"block lengths must be integers of at least 1, not {tuple(blocks)}")
    block_bytes = dtype.itemsize
    for b in blocks:
        block_bytes *= int(b)
    if block_bytes > _BLOSC2_MAXBLOCKSIZE:
        raise ValueError(f"a block of shape {tuple(blocks)} holds {block_bytes} bytes, more than Blosc2's maximum of "
                         f"{_BLOSC2_MAXBLOCKSIZE}")


def encode_chunk(chunk, blocks, filters=(Filter.DELTAZIG, Filter.SHUFFLE), filters_meta=None, codec=Codec.ZSTD,
                 clevel=1):
    """Compress one chunk into a Blosc2 B2ND frame, the form the HDF5-Blosc2 filter stores, single-threaded.

    blocks is the Blosc2 block shape; filters (at most 6) run in order before the codec, each with the meta value at
    the same position of filters_meta (0 if omitted). At the position of Filter.DELTAZIG, Deltazig.AUTO compresses the
    chunk with Deltazig.TIME and with Deltazig.TIME_HAAR and returns the smaller frame.
    """
    chunk = np.ascontiguousarray(chunk)
    _check_chunk(chunk.dtype, chunk.ndim, blocks)
    if len(filters) > 6:
        raise ValueError("Blosc2 allows at most 6 filters")
    meta = list(filters_meta or [])
    if Deltazig.SAMPLED in meta:
        raise ValueError("Deltazig.SAMPLED chooses a mode over a sequence of chunks; use write_dataset or ModeSampler")
    if Deltazig.AUTO in meta:
        i = meta.index(Deltazig.AUTO)
        if i >= len(filters) or filters[i] != Filter.DELTAZIG:
            raise ValueError("Deltazig.AUTO must be at the position of Filter.DELTAZIG in filters")
        frames = [encode_chunk(chunk, blocks, filters, meta[:i] + [mode] + meta[i + 1:], codec, clevel)
                  for mode in (Deltazig.TIME, Deltazig.TIME_HAAR)]
        return min(frames, key=len)
    shape = np.array(chunk.shape, dtype=np.int64)
    bs = np.array(blocks, dtype=np.int32)
    f = np.zeros(6, np.uint8)
    f[:len(filters)] = filters
    m = np.zeros(6, np.uint8)
    m[:len(meta)] = meta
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
    ndim = len(stored_blocks(buf))
    if len(start) != ndim or len(stop) != ndim:
        raise ValueError(f"start and stop must have one entry per dimension of the frame ({ndim})")
    lo = np.array(start, np.int64)
    hi = np.array(stop, np.int64)
    out = np.empty(tuple(hi - lo), dtype=dtype)
    n = _chunk_lib().b2slice(buf, len(buf), lo.ctypes.data, hi.ctypes.data, out.ctypes.data, out.nbytes)
    if n != out.nbytes:
        raise RuntimeError("Blosc2 decoding failed")
    return out


def stored_blocks(buf):
    """The block shape stored in a B2ND frame."""
    bs = np.zeros(_B2ND_MAX_DIM, np.int32)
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


def time_blocks(chunk_shape, rows=2000):
    """A block shape that spans all but the first dimension of the chunk and at most `rows` entries of the first.

    Blosc2 extends a chunk to a whole number of blocks along every dimension and compresses the extension as data.
    Reading and writing an extended chunk is slower than its size alone suggests: in the ephys-lossless-compression
    benchmark, blocks of 2000 samples by 128 channels, which extend a chunk of 30175 samples by 6%, were decoded 21%
    more slowly than blocks of 1775 samples, which divide it. The block length is therefore the largest divisor of
    the chunk length that is at most `rows`. If that divisor is less than rows / 2, as it is for a chunk length that
    is prime, the chunk is split into ceil(length / rows) blocks of nearly equal length, which extends it by fewer
    rows than there are blocks.

    Blocks of 2000 samples by all channels were among the fastest to encode and decode in that benchmark, on the
    recordings whose chunk length 2000 divides (16 to 384 channels at 20 and 30 kHz), and compressed within 0.2% as
    well as blocks of whole chunks.
    """
    if rows < 1:
        raise ValueError("rows must be at least 1")
    n = int(chunk_shape[0])
    k = max(d for d in range(1, min(n, rows) + 1) if n % d == 0)
    if 2 * k < min(n, rows):
        k = -(-n // -(-n // rows))
    return (k,) + tuple(int(s) for s in chunk_shape[1:])


class ModeSampler:
    """Choose the deltazig mode for a sequence of chunks by trying several modes on some of them.

    The chunk at position index is compressed in each of modes (by default Deltazig.TIME and Deltazig.TIME_HAAR) when
    index is a multiple of every, and the mode that gave the smallest chunk is used for it and for the chunks that
    follow, up to the next trial. Encoding then takes about 1 + (len(modes) - 1) / every times as long as in one fixed
    mode. Which mode compresses better depends mostly on the
    recording: across the recordings of the ephys-lossless-compression benchmark, choosing the mode for every chunk
    compressed at most 0.3% better than choosing one mode for each segment of 10 or 20 seconds. Repeated trials let
    the choice follow a recording whose character changes.

    The result for a chunk depends only on the chunk, its index and the last trial at or before that index, so
    encoding the same chunk again at the same index gives the same frame. Chunks are expected in increasing index
    order, starting at 0.
    """

    def __init__(self, every=64, modes=(Deltazig.TIME, Deltazig.TIME_HAAR)):
        if every < 1:
            raise ValueError("every must be at least 1")
        if not modes:
            raise ValueError("modes must name at least one mode")
        self.every = every
        self.modes = tuple(modes)
        self.mode = self.modes[0]

    def encode(self, index, chunk, blocks, filters=(Filter.DELTAZIG, Filter.SHUFFLE), filters_meta=None,
               codec=Codec.ZSTD, clevel=1):
        """Compress one chunk as :func:`encode_chunk` does, with the deltazig mode chosen by this sampler.

        The entry of filters_meta at the position of Filter.DELTAZIG is replaced by the chosen mode.
        """
        filters = list(filters)
        if Filter.DELTAZIG not in filters:
            raise ValueError("ModeSampler needs Filter.DELTAZIG in filters")
        i = filters.index(Filter.DELTAZIG)
        meta = list(filters_meta or [])
        meta += [0] * (len(filters) - len(meta))

        def enc(mode):
            meta[i] = mode
            return encode_chunk(chunk, blocks, filters, meta, codec, clevel)

        if index % self.every == 0:
            frames = {mode: enc(mode) for mode in self.modes}
            self.mode = min(frames, key=lambda mode: len(frames[mode]))
            return frames[self.mode]
        return enc(self.mode)


def write_dataset(group, name, data, chunks, blocks=None, filters=(Filter.DELTAZIG, Filter.SHUFFLE),
                  filters_meta=None, codec=Codec.ZSTD, clevel=1, trial_every=64):
    """Create group[name] holding data, chunked as chunks, every chunk written directly in Blosc2 B2ND form.

    blocks is the Blosc2 block shape, :func:`time_blocks` of chunks if None. Edge chunks are padded with zeros to the
    full chunk shape, as the HDF5-Blosc2 filter expects. filters_meta is as in :func:`encode_chunk`, and also accepts
    Deltazig.SAMPLED at the position of Filter.DELTAZIG, which chooses the deltazig mode with a :class:`ModeSampler`
    that tries both modes on every trial_every-th chunk, in the order in which chunks are written (C order of the
    chunk grid). With filters_meta None, Deltazig.SAMPLED is used if filters include Filter.DELTAZIG, and 0 for every
    other filter.

    data can be anything with shape and dtype that can be sliced, such as an h5py dataset or a memory map, and is read
    one chunk at a time. Anything else is converted with numpy.asarray. If writing any chunk fails, group[name] is
    deleted and the exception is raised again, so a dataset is never left with chunks missing.

    The filter settings stored with the dataset are those of plain Blosc2 (a byte shuffle and codec), because the
    HDF5-Blosc2 filter has no setting for deltazig. A later write through h5py therefore compresses each chunk it
    changes without deltazig. The values stay correct, because every chunk records its own filters.
    """
    if not (hasattr(data, "shape") and hasattr(data, "dtype")):
        data = np.asarray(data)
    shape, dtype = tuple(int(s) for s in data.shape), np.dtype(data.dtype)
    if blocks is None:
        blocks = time_blocks(chunks)
    _check_chunk(dtype, len(shape), blocks)
    filters = list(filters)
    meta = list(filters_meta or [])
    if filters_meta is None and Filter.DELTAZIG in filters:
        meta = [0] * len(filters)
        meta[filters.index(Filter.DELTAZIG)] = Deltazig.SAMPLED
    sampler = ModeSampler(trial_every) if Deltazig.SAMPLED in meta else None
    if sampler is not None and (Filter.DELTAZIG not in filters or meta.index(Deltazig.SAMPLED) !=
                                filters.index(Filter.DELTAZIG)):
        raise ValueError("Deltazig.SAMPLED must be at the position of Filter.DELTAZIG in filters")
    d = group.create_dataset(name, shape=shape, dtype=dtype, chunks=tuple(chunks),
                             compression=BLOSC2_HDF5_FILTER_ID, compression_opts=(0, 0, 0, 0, clevel, 1, codec))
    grid = [range(0, s, c) for s, c in zip(shape, chunks)]
    try:
        for index, origin in enumerate(np.stack(np.meshgrid(*grid, indexing="ij"), -1).reshape(-1, len(shape))):
            sl = tuple(slice(int(o), min(int(o) + c, s)) for o, c, s in zip(origin, chunks, shape))
            part = np.asarray(data[sl])
            if part.shape != tuple(chunks):
                full = np.zeros(chunks, dtype=dtype)
                full[tuple(slice(0, p) for p in part.shape)] = part
                part = full
            if sampler is not None:
                frame = sampler.encode(index, part, blocks, filters, meta, codec, clevel)
            else:
                frame = encode_chunk(part, blocks, filters, meta, codec, clevel)
            d.id.write_direct_chunk(tuple(int(o) for o in origin), frame)
    except BaseException:
        del group[name]
        raise
    return d
