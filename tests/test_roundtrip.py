"""Round trips through the HDF5-Blosc2 filter built with deltazz.

Each case writes chunks with the bundled encoder and reads them back through h5py and the plugin, so the filter's
forward and backward transforms, its use of the block shape, and the B2ND copy into the chunk are all exercised.
"""
import os

import blosc2_deltazz as bd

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
    """Band-limited noise with per-channel offsets, the kind of signal deltazz targets."""
    x = np.cumsum(RNG.normal(0, 3, (n, c)), axis=0)
    x -= np.convolve(x[:, 0], np.ones(50) / 50, mode="same")[:, None]
    return (x + RNG.integers(-100, 100, c)).astype(dtype)


# Block shapes: time-major all channels, one channel, a channel group, and a block length that does not divide the
# chunk (padded blocks), on a chunk shape that does not divide the data (edge chunks).
BLOCKS = [(500, 64), (3000, 1), (1000, 16), (700, 64), (128, 8)]


@pytest.mark.parametrize("blocks", BLOCKS)
@pytest.mark.parametrize("fast_copy", ["0", "1"])
def test_ephys_roundtrip(tmp_path, blocks, fast_copy, monkeypatch):
    monkeypatch.setenv("B2ND_FAST_NARROW_COPY", fast_copy)
    data = ephys_like(7000, 64)
    y, _ = roundtrip(tmp_path, data, (3000, 64), blocks)
    assert np.array_equal(y, data)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.int64])
def test_dtypes_and_extremes(tmp_path, dtype):
    # Alternating extremes make every difference overflow, which the filter must undo by wrapping.
    info = np.iinfo(dtype)
    data = np.where(RNG.random((4000, 8)) < 0.5, info.min, info.max).astype(dtype)
    data[::7] = RNG.integers(info.min, info.max, size=data[::7].shape, dtype=dtype, endpoint=True)
    y, _ = roundtrip(tmp_path, data, (2000, 8), (500, 8))
    assert np.array_equal(y, data)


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
    _, size_delta = roundtrip(tmp_path, data, (6000, c), (2000, c))
    _, size_plain = roundtrip(tmp_path, data, (6000, c), (2000, c), filters=(bd.Filter.SHUFFLE,))
    assert size_delta * 2 < size_plain


def test_three_dimensional(tmp_path):
    # Stride is the product of all block dimensions after the first.
    data = ephys_like(6000, 48).reshape(6000, 6, 8)
    y, _ = roundtrip(tmp_path, data, (2000, 6, 8), (500, 6, 8))
    assert np.array_equal(y, data)


def test_plugin_is_this_build():
    assert os.environ["HDF5_PLUGIN_PATH"] == str(bd.PLUGIN_DIR)
    assert any(p.name.startswith("libh5blosc2_deltazz") for p in bd.PLUGIN_DIR.iterdir())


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


@pytest.mark.parametrize("blocks", [(30000, 1), (2000, 64), (700, 16)])
@pytest.mark.parametrize("fast_copy", ["0", "1"])
def test_decode_chunk(blocks, fast_copy, monkeypatch):
    monkeypatch.setenv("B2ND_FAST_NARROW_COPY", fast_copy)
    data = ephys_like(30000, 64)
    frame = bd.encode_chunk(data, blocks)
    assert bd.stored_blocks(frame) == blocks
    assert np.array_equal(bd.decode_chunk(frame, data.shape, data.dtype), data)


@pytest.mark.parametrize("blocks", BLOCKS)
def test_decode_slice(blocks):
    # Regions with unaligned edges, regions that span several blocks in both axes, one sample, and the whole chunk.
    data = ephys_like(3000, 64)
    frame = bd.encode_chunk(data, blocks)
    for start, stop in [((0, 3), (3000, 4)), ((123, 5), (2111, 37)), ((2999, 0), (3000, 64)), ((0, 0), (3000, 64)),
                        ((700, 16), (1400, 32))]:
        got = bd.decode_slice(frame, start, stop, data.dtype)
        assert np.array_equal(got, data[start[0]:stop[0], start[1]:stop[1]]), (blocks, start, stop)
    with pytest.raises(RuntimeError):
        bd.decode_slice(frame, (0, 0), (3001, 64), data.dtype)
