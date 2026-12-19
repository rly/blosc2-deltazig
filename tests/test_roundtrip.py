"""Round trips through the HDF5-Blosc2 filter built with deltazig.

Each case writes chunks with the bundled encoder and reads them back through h5py and the plugin, so the filter's
forward and backward transforms, its use of the block shape, and the B2ND copy into the chunk are all exercised.
"""
import ctypes
import os
import subprocess
import sys

import blosc2_deltazig as bd

bd.use_plugin()

import h5py  # noqa: E402  (HDF5_PLUGIN_PATH must be set before h5py loads a filter plugin)
import numpy as np  # noqa: E402
import pytest  # noqa: E402

RNG = np.random.default_rng(0)


def roundtrip(tmp_path, data, chunks, blocks, **kw):
    path = tmp_path / "t.h5"
    with h5py.File(path, "w") as f:
        bd.write_dataset(f, "x", data, chunks, blocks, **kw)
    with h5py.File(path, "r") as f:
        return f["x"][...], f["x"].id.get_storage_size()


def ephys_like(n, c, dtype=np.int16):
    """Band-limited noise with per-channel offsets, the kind of signal deltazig targets."""
    x = np.cumsum(RNG.normal(0, 3, (n, c)), axis=0)
    x -= np.convolve(x[:, 0], np.ones(50) / 50, mode="same")[:, None]
    return (x + RNG.integers(-100, 100, c)).astype(dtype)


# Block shapes: time-major all channels, one channel, a channel group, and a block length that does not divide the
# chunk (padded blocks), on a chunk shape that does not divide the data (edge chunks).
BLOCKS = [(500, 64), (3000, 1), (1000, 16), (700, 64), (128, 8)]
MODES = [bd.Deltazig.TIME, bd.Deltazig.TIME_HAAR, bd.Deltazig.TIME_MEAN, bd.Deltazig.TIME_SLOT_MEAN]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("blocks", BLOCKS)
@pytest.mark.parametrize("fast_copy", ["0", "1"])
def test_ephys_roundtrip(tmp_path, blocks, fast_copy, mode, monkeypatch):
    monkeypatch.setenv("B2ND_FAST_NARROW_COPY", fast_copy)
    data = ephys_like(7000, 64)
    y, _ = roundtrip(tmp_path, data, (3000, 64), blocks, filters_meta=(mode,))
    assert np.array_equal(y, data)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.int64])
def test_dtypes_and_extremes(tmp_path, dtype, mode):
    # Alternating extremes make every difference, every Haar sum and difference, and every sum of the mean modes
    # overflow, which the filter must undo by wrapping.
    info = np.iinfo(dtype)
    data = np.where(RNG.random((4000, 8)) < 0.5, info.min, info.max).astype(dtype)
    data[::7] = RNG.integers(info.min, info.max, size=data[::7].shape, dtype=dtype, endpoint=True)
    y, _ = roundtrip(tmp_path, data, (2000, 8), (500, 8), filters_meta=(mode,))
    assert np.array_equal(y, data)


@pytest.mark.parametrize("width", [2, 3, 5, 7, 63, 385])
def test_haar_row_lengths(width):
    # Rows of odd length leave an unpaired element at one or more Haar levels, which must be carried to the next.
    data = ephys_like(1000, width)
    frame = bd.encode_chunk(data, (250, width), filters_meta=(bd.Deltazig.TIME_HAAR,))
    assert np.array_equal(bd.decode_chunk(frame, data.shape, data.dtype), data)


def test_partial_reads(tmp_path):
    data = ephys_like(9000, 32)
    path = tmp_path / "t.h5"
    with h5py.File(path, "w") as f:
        bd.write_dataset(f, "x", data, (3000, 32), (1000, 32))
    with h5py.File(path, "r") as f:
        d = f["x"]
        assert np.array_equal(d[1234:5678, 3:17], data[1234:5678, 3:17])
        assert np.array_equal(d[8999], data[8999])


def test_delta_is_per_channel(tmp_path):
    # With blocks spanning all channels, the difference must be taken along time (a stride of one row), not between
    # neighboring channels. Independent channels with large offsets compress far better when it is.
    n, c = 12000, 64
    smooth = np.cumsum(RNG.integers(-2, 3, (n, c)), axis=0)
    data = (smooth + RNG.integers(-20000, 20000, c)).astype(np.int16)
    _, size_delta = roundtrip(tmp_path, data, (6000, c), (2000, c), filters_meta=(bd.Deltazig.TIME,))
    _, size_plain = roundtrip(tmp_path, data, (6000, c), (2000, c), filters=(bd.Filter.SHUFFLE,))
    assert size_delta * 2 < size_plain


def test_narrow_blocks_difference_along_time(tmp_path):
    # In blocks narrower than the chunk, the difference must be taken one block row back (the block's width), not
    # one chunk row back. Round trips cannot tell, because both directions use the same stride, so compare sizes
    # with those of blocks that span all channels.
    n, c = 12000, 64
    data = (np.cumsum(RNG.integers(-2, 3, (n, c)), axis=0) + RNG.integers(-20000, 20000, c)).astype(np.int16)
    _, size_full = roundtrip(tmp_path, data, (6000, c), (2000, c), filters_meta=(bd.Deltazig.TIME,))
    for blocks in [(2000, 16), (6000, 1)]:
        _, size = roundtrip(tmp_path, data, (6000, c), blocks, filters_meta=(bd.Deltazig.TIME,))
        assert size < 1.1 * size_full, blocks


def shared_and_independent(n, c):
    """Channels that share a large signal on top of small independent ones, and independent channels."""
    common = np.cumsum(RNG.normal(0, 40, n))[:, None]
    own = np.cumsum(RNG.integers(-1, 2, (n, c)), axis=0)
    shared = (common + own).astype(np.int16)
    indep = (np.cumsum(RNG.normal(0, 40, (n, c)), axis=0) % 30000).astype(np.int16)
    return shared, indep


def test_haar_removes_shared_signal():
    # The Haar mode must store a signal common to all channels once, and AUTO must pick it. With independent channels
    # only, AUTO must pick the plain difference.
    n, c = 6000, 64
    shared, indep = shared_and_independent(n, c)
    sizes = {}
    for name, data in [("shared", shared), ("indep", indep)]:
        for mode in [*MODES, bd.Deltazig.AUTO]:
            frame = bd.encode_chunk(data, (2000, c), filters_meta=(mode,))
            assert np.array_equal(bd.decode_chunk(frame, data.shape, data.dtype), data)
            sizes[name, mode] = len(frame)
    assert sizes["shared", bd.Deltazig.TIME_HAAR] * 1.5 < sizes["shared", bd.Deltazig.TIME]
    assert sizes["shared", bd.Deltazig.AUTO] == sizes["shared", bd.Deltazig.TIME_HAAR]
    assert sizes["indep", bd.Deltazig.TIME] < sizes["indep", bd.Deltazig.TIME_HAAR]
    assert sizes["indep", bd.Deltazig.AUTO] == sizes["indep", bd.Deltazig.TIME]


def test_mean_modes_remove_shared_signals():
    # TIME_MEAN must remove a signal shared by all channels while keeping each channel's own noise, so it must beat
    # the Haar mode, whose differences of neighbors double that noise. TIME_SLOT_MEAN must remove 12 signals, each
    # shared by the channels j with the same (j mod 24) // 2, which a mean over all channels cannot, and a
    # ModeSampler given the modes must choose it.
    n, c = 6000, 384
    shared, _ = shared_and_independent(n, c)
    slots = np.cumsum(RNG.normal(0, 40, (n, 12)), axis=0)[:, (np.arange(c) % 24) // 2]
    by_slot = (slots + np.cumsum(RNG.integers(-1, 2, (n, c)), axis=0)).astype(np.int16)
    sizes = {}
    for name, data in [("shared", shared), ("slot", by_slot)]:
        for mode in MODES:
            frame = bd.encode_chunk(data, (2000, c), filters_meta=(mode,))
            assert np.array_equal(bd.decode_chunk(frame, data.shape, data.dtype), data)
            sizes[name, mode] = len(frame)
    assert sizes["shared", bd.Deltazig.TIME_MEAN] * 1.5 < sizes["shared", bd.Deltazig.TIME]
    assert sizes["shared", bd.Deltazig.TIME_MEAN] < sizes["shared", bd.Deltazig.TIME_HAAR]
    assert sizes["slot", bd.Deltazig.TIME_SLOT_MEAN] * 1.5 < sizes["slot", bd.Deltazig.TIME_MEAN]
    sampler = bd.ModeSampler(1, modes=(bd.Deltazig.TIME, bd.Deltazig.TIME_MEAN, bd.Deltazig.TIME_SLOT_MEAN))
    sampler.encode(0, by_slot, (2000, c))
    assert sampler.mode == bd.Deltazig.TIME_SLOT_MEAN


def mean_reference(chunk, mode):
    """The filter's forward transform in TIME_MEAN or TIME_SLOT_MEAN mode for a chunk that is one block, as uint16."""
    d = np.diff(chunk.astype(np.int64), axis=0, prepend=0)
    c = d.shape[1]
    group = np.zeros(c, int) if mode == bd.Deltazig.TIME_MEAN else (np.arange(c) % 24) // 2
    out = d.copy()
    for g in np.unique(group):
        idx = np.flatnonzero(group == g)
        first = np.cumsum(d[:, idx], axis=1)
        for k in range(1, len(idx)):
            m = k.bit_length() - 1
            out[:, idx[k]] -= first[:, (1 << m) - 1] >> m
    out = out.astype(np.int16).astype(np.int32)
    return ((out << 1) ^ (out >> 15)).astype(np.uint16)


@pytest.mark.parametrize("mode", [bd.Deltazig.TIME_MEAN, bd.Deltazig.TIME_SLOT_MEAN])
@pytest.mark.parametrize("width", [1, 2, 5, 23, 24, 25, 33, 64, 97, 384, 385])
def test_mean_modes_follow_the_documented_rule(mode, width):
    # Round trips cannot tell whether encoder and decoder share a wrong predictor (a tile boundary off by one, a
    # wrong group), so compare the filter's output with the rule written out above. Compressing that output with a
    # shuffle alone must give a frame of the same size as the filter followed by the same shuffle.
    data = ephys_like(1000, width)
    frame = bd.encode_chunk(data, (1000, width), filters_meta=(mode,))
    ref = bd.encode_chunk(mean_reference(data, mode), (1000, width), filters=(bd.Filter.SHUFFLE,))
    assert len(frame) == len(ref)


def test_sampled_mode_schedule(tmp_path):
    # write_dataset by default tries both modes on every trial_every-th chunk and keeps the winner for the chunks up
    # to the next trial. Here independent channels (plain difference wins) are followed by shared ones (Haar wins),
    # and a trial every second chunk must switch the mode for the second half, so the stored chunks must be exactly
    # TIME, TIME, TIME_HAAR, TIME_HAAR.
    rows, c, blocks = 2000, 64, (1000, 64)
    shared, indep = shared_and_independent(2 * rows, c)
    data = np.concatenate([indep, shared])
    expected = [bd.Deltazig.TIME, bd.Deltazig.TIME, bd.Deltazig.TIME_HAAR, bd.Deltazig.TIME_HAAR]
    frames = [{mode: bd.encode_chunk(data[k * rows:(k + 1) * rows], blocks, filters_meta=(mode,)) for mode in MODES}
              for k in range(4)]
    # Preconditions: the trial chunks favor the expected modes.
    assert len(frames[0][bd.Deltazig.TIME]) < len(frames[0][bd.Deltazig.TIME_HAAR])
    assert len(frames[2][bd.Deltazig.TIME_HAAR]) < len(frames[2][bd.Deltazig.TIME])
    with h5py.File(tmp_path / "t.h5", "w") as f:
        bd.write_dataset(f, "x", data, (rows, c), blocks, trial_every=2)
    with h5py.File(tmp_path / "t.h5", "r") as f:
        d = f["x"]
        assert np.array_equal(d[...], data)
        for k, mode in enumerate(expected):
            _, frame = d.id.read_direct_chunk((k * rows, 0))
            assert frame == frames[k][mode], k


@pytest.mark.parametrize("mode", MODES)
def test_chunk_outside_b2nd_is_rejected(mode):
    # The stride comes from the B2ND metalayer of the super-chunk. A chunk decoded on its own, without it, must fail
    # instead of being decoded with a guessed stride.
    lib = ctypes.CDLL(str(bd.CHUNK_LIB))
    P = ctypes.c_void_p
    lib.blosc2_schunk_from_buffer.restype = P
    lib.blosc2_schunk_from_buffer.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_bool]
    lib.blosc2_schunk_get_chunk.argtypes = [P, ctypes.c_int64, ctypes.POINTER(P), ctypes.POINTER(ctypes.c_bool)]
    lib.blosc2_decompress.argtypes = [P, ctypes.c_int32, P, ctypes.c_int32]
    lib.blosc2_schunk_free.argtypes = [P]
    data = ephys_like(4000, 64)
    frame = bd.encode_chunk(data, (1000, 64), filters_meta=(mode,))
    schunk = lib.blosc2_schunk_from_buffer(frame, len(frame), False)
    chunk, needs_free = P(), ctypes.c_bool()
    nbytes = lib.blosc2_schunk_get_chunk(schunk, 0, ctypes.byref(chunk), ctypes.byref(needs_free))
    assert nbytes > 0
    out = np.empty_like(data)
    rc = lib.blosc2_decompress(chunk, nbytes, out.ctypes.data, out.nbytes)
    if needs_free:
        ctypes.CDLL(None).free(chunk)
    lib.blosc2_schunk_free(schunk)
    assert rc < 0


def test_unknown_mode_is_rejected():
    # A chunk written with a mode this version does not know must not be decoded. The filters' meta values follow
    # their codes 8 bytes later, in the chunk header (offsets 0x10 and 0x18) and in the frame header.
    data = ephys_like(2000, 16)
    with pytest.raises(RuntimeError):
        bd.encode_chunk(data, (1000, 16), filters_meta=(4,))
    frame = bytearray(bd.encode_chunk(data, (1000, 16), filters_meta=(bd.Deltazig.TIME_HAAR,)))
    codes = bytes([bd.Filter.DELTAZIG, bd.Filter.SHUFFLE, 0, 0, 0, 0])
    starts = [i for i in range(len(frame) - 14) if frame[i:i + 6] == codes and frame[i + 8] == 1]
    assert starts
    for i in starts:
        frame[i + 8] = 4
    with pytest.raises(RuntimeError):
        bd.decode_chunk(bytes(frame), data.shape, data.dtype)


@pytest.mark.parametrize("mode", MODES)
def test_three_dimensional(tmp_path, mode):
    # Stride is the product of all block dimensions after the first, and Haar runs over all of them.
    data = ephys_like(6000, 48).reshape(6000, 6, 8)
    y, _ = roundtrip(tmp_path, data, (2000, 6, 8), (500, 6, 8), filters_meta=(mode,))
    assert np.array_equal(y, data)


def test_many_dimensions():
    # stored_blocks must hold up to B2ND_MAX_DIM (16) dimensions.
    data = ephys_like(128, 8).reshape(4, 2, 2, 2, 2, 2, 2, 2, 2)
    blocks = (2, 2, 2, 2, 2, 2, 2, 2, 2)
    frame = bd.encode_chunk(data, blocks)
    assert bd.stored_blocks(frame) == blocks
    assert np.array_equal(bd.decode_chunk(frame, data.shape, data.dtype), data)



@pytest.mark.parametrize("chunk, blocks, error, match", [
    (np.empty((4, 4), object), (4, 4), TypeError, "numeric dtype"),
    (np.zeros((1,) * 17, np.int16), (1,) * 17, ValueError, "1 to 16 dimensions"),
    (np.zeros((8, 4), np.int16), (0, 4), ValueError, "at least 1"),
    (np.zeros((8, 4), np.int16), (-4, 4), ValueError, "at least 1"),
    (np.zeros((8, 4), np.int16), (2.5, 4), ValueError, "at least 1"),
    (np.zeros((8, 4), np.int16), (2**16, 2**14), ValueError, "maximum"),
])
def test_invalid_chunks_are_rejected(chunk, blocks, error, match):
    with pytest.raises(error, match=match):
        bd.encode_chunk(chunk, blocks)


def test_encoder_rejects_ranks_beyond_b2nd():
    # b2enc copies the chunk shape into an array of B2ND_MAX_DIM (16) entries, so it must refuse a higher rank before
    # the copy, also when it is called without the checks of encode_chunk. Run in a child process, which a write past
    # the array can abort.
    code = """
import ctypes, numpy as np, blosc2_deltazig as bd
lib = bd._chunk_lib()
for ndim in (17, 24, 64):
    x = np.zeros((1,) * (ndim - 1) + (4,), np.int16)
    shape, blocks = np.array(x.shape, np.int64), np.array(x.shape, np.int32)
    filters, meta = np.array([bd.Filter.DELTAZIG, bd.Filter.SHUFFLE, 0, 0, 0, 0], np.uint8), np.zeros(6, np.uint8)
    out = ctypes.POINTER(ctypes.c_uint8)()
    print(lib.b2enc(x.ctypes.data, x.nbytes, ndim, shape.ctypes.data, blocks.ctypes.data, 2, filters.ctypes.data,
                    meta.ctypes.data, bd.Codec.ZSTD, 1, ctypes.byref(out)), flush=True)
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert (r.returncode, r.stdout.split()) == (0, ["-1"] * 3), r.stderr


def test_failed_write_removes_dataset(tmp_path, monkeypatch):
    # A chunk that fails to encode must not leave a dataset whose unwritten chunks read back as zeros.
    encode, calls = bd.encode_chunk, []

    def fail_on_third(*args, **kw):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("injected failure")
        return encode(*args, **kw)

    monkeypatch.setattr(bd, "encode_chunk", fail_on_third)
    with h5py.File(tmp_path / "t.h5", "w") as f:
        with pytest.raises(RuntimeError, match="injected failure"):
            bd.write_dataset(f, "x", ephys_like(5000, 8), (1000, 8), (500, 8), filters_meta=(bd.Deltazig.TIME,))
        assert "x" not in f


class SlicedOnly:
    """An array that can be read only in slices, as a recording in an h5py dataset should be."""

    def __init__(self, x):
        self.x, self.shape, self.dtype, self.read_sizes = x, x.shape, x.dtype, []

    def __getitem__(self, sl):
        out = self.x[sl]
        self.read_sizes.append(out.size)
        return out

    def __array__(self, *args, **kwargs):
        pytest.fail("write_dataset converted the whole input to an array")


def test_write_dataset_reads_one_chunk_at_a_time(tmp_path):
    data = ephys_like(5000, 8)
    src = SlicedOnly(data)
    y, _ = roundtrip(tmp_path, src, (1000, 8), (500, 8))
    assert np.array_equal(y, data)
    assert max(src.read_sizes) <= 1000 * 8


def test_plugin_is_this_build():
    assert os.environ["HDF5_PLUGIN_PATH"] == str(bd.PLUGIN_DIR)
    assert any(p.name.startswith("libh5blosc2_deltazig") for p in bd.PLUGIN_DIR.iterdir())


@pytest.mark.parametrize("chunk_shape", [(30000, 384), (2500, 384), (20000, 128), (30000, 32), (3000, 1)])
@pytest.mark.parametrize("clevel", [1, 6, 9])
def test_default_blocks_match_filter(tmp_path, chunk_shape, clevel):
    """default_blocks must give the block shape that the HDF5-Blosc2 filter picks when it compresses by itself."""
    data = ephys_like(*chunk_shape)
    with h5py.File(tmp_path / "t.h5", "w") as f:
        d = f.create_dataset("x", data=data, chunks=chunk_shape, compression=bd.BLOSC2_HDF5_FILTER_ID,
                             compression_opts=(0, 0, 0, 0, clevel, bd.Filter.BITSHUFFLE, bd.Codec.ZSTD))
        _, frame = d.id.read_direct_chunk((0, 0))
    assert bd.stored_blocks(frame) == bd.default_blocks(chunk_shape, data.dtype, bd.Codec.ZSTD, clevel)
    assert np.array_equal(bd.decode_chunk(frame, chunk_shape, data.dtype), data)


@pytest.mark.parametrize("chunk_shape, blocks", [
    ((30000, 384), (2000, 384)),    # 2000 divides the chunk
    ((2500, 384), (1250, 384)),     # largest divisor below 2000
    ((30175, 128), (1775, 128)),
    ((1250, 128), (1250, 128)),     # chunk shorter than 2000
    ((29959, 512), (1998, 512)),    # prime length: 15 nearly equal blocks
    ((30000, 4, 8), (2000, 4, 8)),
])
def test_time_blocks(chunk_shape, blocks):
    assert bd.time_blocks(chunk_shape) == blocks


def test_write_dataset_default_blocks(tmp_path):
    data = ephys_like(5000, 8)
    with h5py.File(tmp_path / "t.h5", "w") as f:
        d = bd.write_dataset(f, "x", data, (2500, 8))
        _, frame = d.id.read_direct_chunk((0, 0))
    assert bd.stored_blocks(frame) == (1250, 8)


@pytest.mark.parametrize("blocks", [(30000, 1), (2000, 64), (700, 16)])
@pytest.mark.parametrize("fast_copy", ["0", "1"])
def test_decode_chunk(blocks, fast_copy, monkeypatch):
    monkeypatch.setenv("B2ND_FAST_NARROW_COPY", fast_copy)
    data = ephys_like(30000, 64)
    frame = bd.encode_chunk(data, blocks)
    assert bd.stored_blocks(frame) == blocks
    assert np.array_equal(bd.decode_chunk(frame, data.shape, data.dtype), data)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("blocks", BLOCKS)
def test_decode_slice(blocks, mode):
    # Regions with unaligned edges, regions that span several blocks in both axes, one sample, and the whole chunk.
    data = ephys_like(3000, 64)
    frame = bd.encode_chunk(data, blocks, filters_meta=(mode,))
    for start, stop in [((0, 3), (3000, 4)), ((123, 5), (2111, 37)), ((2999, 0), (3000, 64)), ((0, 0), (3000, 64)),
                        ((700, 16), (1400, 32))]:
        got = bd.decode_slice(frame, start, stop, data.dtype)
        assert np.array_equal(got, data[start[0]:stop[0], start[1]:stop[1]]), (blocks, start, stop)
    with pytest.raises(RuntimeError):
        bd.decode_slice(frame, (0, 0), (3001, 64), data.dtype)
    # A region with fewer dimensions than the frame would make the decoder read past the given bounds.
    with pytest.raises(ValueError):
        bd.decode_slice(frame, (0,), (10,), data.dtype)
