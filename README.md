# blosc2-deltazz

A Blosc2 filter that stores each value of a multichannel integer recording as its difference from the same channel's previous sample, so that HDF5 files of extracellular electrophysiology data can be compressed about as well as with audio codecs or pcodec, at Blosc2's speed.

On 120 one-second chunks of Neuropixels 1.0 AP-band data (two IBL sessions, four probes), read through h5py on one thread of an Apple M1 Pro:

| Setting | Compression ratio | Encode (MB/s) | Decode (MB/s) |
|---|---|---|---|
| gzip level 4 (the usual setting on DANDI) | 1.93 | 62 | 319 |
| Blosc2 zstd 6 with bitshuffle | 2.29 | 288 | 1,020 |
| **Blosc2 deltazz + shuffle + zstd 1, blocks of 2000 samples × 384 channels** | **3.42** | **1,379** | **1,742** |
| pcodec level 8, channel-major (Zarr only)¹ | 3.46 | 139 | 926 |
| WavPack level 3, lossless (Zarr only) | 3.44 | 48 | 73 |

¹ The pcodec decode speed leaves out the transpose back to time-major order, which takes about a fifth of the decode time.

Results on more datasets, and the benchmark harness, are in [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression).

## How it works

Blosc2 splits each HDF5 chunk into blocks and passes each block through a pipeline of filters before compressing it. deltazz is one such filter. For a block of shape (n0, n1, ..., nk), it replaces every value with its difference from the value `n1 × ... × nk` elements earlier, which for a (time, channels) block is the same channel's previous sample, and keeps the block's first row as it is. It then maps each signed difference to an unsigned value with zigzag encoding (0, −1, 1, −2, 2 become 0, 1, 2, 3, 4), so that small differences of either sign have a high byte of zero. A byte shuffle then groups the high bytes, which compress to almost nothing, and zstd's entropy coder stores the low bytes.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/deltazz-bytes-dark.png"><img src="docs/deltazz-bytes.png" alt="Byte strips of 48 samples of one channel with and without deltazz, and bars of the compressed sizes of one block's high and low bytes: 724 kB with shuffle only and 451 kB with deltazz and shuffle." width="800"></picture>

The high and low bytes of 48 consecutive samples of one channel, and the compressed sizes of the byte streams of one block of 2000 samples by 384 channels, from one second of an IBL Neuropixels AP-band recording (DANDI 000409). Without deltazz, the high byte switches between 0 and 255 as the values cross zero. With deltazz, every high byte is 0, and the high bytes of the whole block are compressed to 96 bytes.

Arithmetic wraps around at the type's width, so the transform is exactly invertible for any input. The filter reads the block shape from Blosc2's B2ND metadata and supports items of 1, 2, 4 and 8 bytes.

Blocks that span all channels are the fastest choice for reading whole chunks. In them, the inverse transform adds whole rows at a time, which the compiler vectorizes, and the blocks are already in the chunk's byte order, so no copy is needed after decompression. Blocks one channel wide compress about as well on AP-band data (and about 4% worse on LF-band data, where a one-channel block of a one-second chunk is only 5 kB) but decode about three times slower.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/deltazz-blocks-dark.png"><img src="docs/deltazz-blocks.png" alt="A chunk of 4 channels by 6 samples split into blocks one channel wide and into one block of all channels, with the position in memory of a sample and of the value it is subtracted from." width="800"></picture>

In both block layouts, the value of channel 2 at sample t3 (blue) is replaced by its difference from the same channel at sample t2 (orange). In blocks one channel wide, that value is the previous one in memory. In a block of all channels, it is one row back, so whole rows can be subtracted at a time.

The figures in this section are made from the benchmark page of [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) by its `scripts/readme_figures.py`.

Narrower blocks pay off when a reader decompresses only the blocks it needs, which `decode_slice` does. Reading one channel of ten one-second chunks of a Neuropixels AP-band recording took 102 ms with blocks of 2000 samples by all channels, 35 ms with 64-channel blocks and 18 ms with 16-channel blocks. The HDF5 filter pipeline always decompresses whole chunks, so reads through h5py do not get this benefit, and python-blosc2 (which b2h5py uses for such reads) cannot decode deltazz chunks.

## Contents

- `src/deltazz/`: the filter.
- `patches/0001-register-deltazz-filter.patch`: registers the filter in c-blosc2 under ID 37.
- `patches/0002-b2nd-fast-narrow-block-copy.patch`: an optional faster copy of decompressed blocks into the chunk, for blocks narrower than the chunk, turned on by the environment variable `B2ND_FAST_NARROW_COPY=1`. It speeds up reads of one-channel blocks by about 50% and is not needed for blocks that span all channels.
- `src/b2chunk.c`: functions that compress one chunk into the B2ND frame that the HDF5-Blosc2 filter stores, with a block shape and filter pipeline chosen by the caller, decompress a frame through the same calls as the filter, decompress a region of a frame from only the blocks that overlap it, and report the block shape that the filter chooses by itself.
- `python/blosc2_deltazz/`: a Python wrapper to write HDF5 datasets with the encoder, to point HDF5 at the plugin, and to compress and decompress single chunks without HDF5 (as the benchmark does).
- `build.sh`: builds everything from hdf5plugin 7.1.0's vendored copies of c-blosc2 (3.3.2), the HDF5-Blosc2 filter and lz4, with the two patches applied.

## Build and use

Build in a conda environment with h5py, HDF5, zstd and zlib from conda-forge:

```bash
./build.sh            # uses $CONDA_PREFIX for HDF5, zstd and zlib
pip install -e .
pytest tests
```

```python
import blosc2_deltazz as bd
bd.use_plugin()       # before h5py first touches a Blosc2 dataset; do not import hdf5plugin
import h5py

with h5py.File("x.h5", "w") as f:
    bd.write_dataset(f, "data", data, chunks=(30000, 384), blocks=(2000, 384))
with h5py.File("x.h5", "r") as f:
    x = f["data"][:30000]
```

Datasets are written with direct chunk writes, because the HDF5-Blosc2 filter's settings can name neither extra Blosc2 filters nor a block shape. Reading works through the ordinary HDF5 filter pipeline.

## Limitations

- **The filter ID is not registered.** ID 37 is the next free ID in c-blosc2's range for Blosc-registered filters but has not been assigned by the Blosc developers. Files written with deltazz can be read only with this build. Use them for benchmarking, not for data you share.
- **Tested only on macOS on Apple silicon.** The build script has an x86-64 branch that has not been run.
- **Direct chunk writes only.** Ordinary `h5py` writes, and so PyNWB, cannot choose deltazz until the HDF5-Blosc2 filter accepts extra filters in its settings.

## Tests

`tests/test_roundtrip.py` writes data with several block shapes (time-major, one-channel, channel groups, padded blocks), item sizes and value ranges, reads it back through HDF5, and checks it is unchanged, with the fast copy off and on. One test checks that the difference is taken along time, by comparing sizes with and without the filter. Other tests check that single chunks and regions of chunks (with edges inside blocks and spanning several blocks) are decoded correctly without HDF5, and that the block shape computed by `default_blocks` is the one the HDF5-Blosc2 filter writes. Each test was checked by breaking the code it covers (the inverse transform, the stride, the fast copy, the block-shape search, the region's origin) and confirming that it failed.

## License

BSD 3-Clause, the license of c-blosc2. The patches modify c-blosc2, copyright the Blosc Development Team.
