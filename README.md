# blosc2-deltazig

A Blosc2 filter that stores each value of a multichannel integer recording as its difference from the same channel's previous sample, so that HDF5 files of extracellular electrophysiology data can be compressed about as well as with audio codecs or pcodec, at Blosc2's speed.

> [!WARNING]
> **Do not use deltazig for data that you keep or share.** Its filter ID (37) has not been assigned by the Blosc developers, so files written with it can be read only with this patched build of c-blosc2, and no released version of hdf5plugin, h5py, PyNWB or any other reader can decode them. A future official Blosc2 filter may be assigned the same ID, and readers that include it would then fail on deltazig chunks or decode them incorrectly. The chunk format may also change before the filter is registered. Use deltazig for benchmarking only, and keep the original data.

The filter applies the transform of the [deltazig](https://github.com/NeurodataWithoutBorders/deltazig) chunk format inside Blosc2. Its chunks are Blosc2 frames, so they cannot be read as deltazig chunks, and deltazig chunks cannot be read by this filter.

This is preliminary work from December 2026. It has been tested on macOS on Apple silicon and on Linux (gcc, with HDF5 and zstd from conda-forge) on arm64 and on x86-64, the latter under emulation.

deltazig and the code and text of this repository were written with Claude Opus 5.5 (Anthropic), an AI model, under the direction of Ryan Ly.

On the AP band of two IBL Neuropixels 1.0 recordings (DANDI 000409, 60 one-second chunks of 384 channels) in the benchmark of [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression), on one thread of an Apple M1 Pro, with chunks compressed in memory through the same c-blosc2 calls as the HDF5-Blosc2 filter:

| Setting | Compression ratio | Encode (MB/s) | Decode (MB/s) |
|---|---|---|---|
| gzip level 4 (the usual setting on DANDI) | 1.93 | 64 | 328 |
| Blosc2 zstd 6 with bitshuffle | 2.28 | 302 | 1,129 |
| Blosc2 deltazig + shuffle + zstd 1, time difference only | 3.45 | 1,402 | 2,202 |
| **Blosc2 deltazig + shuffle + zstd 1, mode chosen by sampling (the default of `write_dataset`)** | **3.49** | **1,150** | **1,854** |
| pcodec level 8, channel-major (Zarr only)¹ | 3.49 | 144 | 773 |
| WavPack level 3, lossless (Zarr only) | 3.46 | 51 | 75 |

The ratio is the total size of the chunks divided by their total compressed size, and the speeds are the total size divided by the total time. Each deltazig block spans 2000 samples of all 384 channels.

¹ The pcodec times include the transposes to and from channel-major order.

On these two AP-band recordings, choosing the mode by sampling gains only 1%, because their neighboring channels share little signal. Where neighboring channels do share a signal, it gains much more. Over the four Neuropixels LF-band recordings of the benchmark, it raised the harmonic mean of the compression ratios from 3.95 to 4.71 (19%), above pcodec's 4.11. With the time difference alone, deltazig's ratio was slightly below pcodec's on both the AP band (3.23 against 3.26 over eight recordings) and the LF band. The modes are described in [How it works](#how-it-works).

Results on more datasets are on the [benchmark page](https://rly.github.io/ephys-lossless-compression/), and the benchmark harness is in [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression).

## How it works

Blosc2 splits each HDF5 chunk into blocks and passes each block through a pipeline of filters before compressing it. deltazig is one such filter. For a block of shape (n0, n1, ..., nk), it replaces every value with its difference from the value `n1 × ... × nk` elements earlier, which for a (time, channels) block is the same channel's previous sample, and keeps the block's first row as it is. It then maps each signed difference to an unsigned value with zigzag encoding (0, −1, 1, −2, 2 become 0, 1, 2, 3, 4), so that small differences of either sign have a high byte of zero. A byte shuffle then groups the high bytes, which compress to almost nothing, and zstd's entropy coder stores the low bytes.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/deltazig-bytes-dark.png"><img src="docs/deltazig-bytes.png" alt="A line of 48 samples of one channel, the high and low bytes of each with and without deltazig, histograms of one block's high and low bytes with and without deltazig, and bars of their compressed sizes: 724 kB with shuffle only and 451 kB with deltazig and shuffle." width="800"></picture>

Forty-eight consecutive samples of one channel and their high and low bytes with and without deltazig, then the byte histograms and compressed sizes of one block of 2000 samples by 384 channels, from one second of an IBL Neuropixels AP-band recording (DANDI 000409). Without deltazig, the high byte switches between 0 and 255 as the values cross zero, so the high bytes of the block are half 0 and half 255. Each high byte then costs about 1 bit after zstd, so they take 104 kB. With deltazig, every high byte is 0, and the high bytes of the whole block are compressed to 96 bytes. The low bytes gain more, because their values are concentrated near 0 (4.63 bits per byte against 6.40), so they are compressed from 621 kB to 451 kB.

Arithmetic wraps around at the type's width, so the transform is exactly invertible for any input. The filter reads the block shape from Blosc2's B2ND metadata, so it works only on chunks of a B2ND array (which is how the HDF5-Blosc2 filter stores them), and fails rather than guess the shape on a chunk taken out of one. It supports items of 1, 2, 4 and 8 bytes.

The filter's meta value selects a mode, which is stored in each chunk. In mode 0 (`Deltazig.TIME`), the differences are zigzag-encoded as described above. In mode 1 (`Deltazig.TIME_HAAR`), an integer Haar transform is applied across each row of differences before the zigzag encoding. Each pair of neighboring values is replaced by their difference and by a rounded mean, and the means are transformed again in the same way until one value is left. A signal that neighboring channels share therefore ends up in a few values, and the other values hold the much smaller differences between neighboring channels. Like the time difference, the transform is exactly invertible.

Modes 2 (`Deltazig.TIME_MEAN`) and 3 (`Deltazig.TIME_SLOT_MEAN`) subtract a mean reference from each row of differences before the zigzag encoding. In mode 2, the difference of channel j (j ≥ 1) is replaced by its difference from the mean of channels 0 to 2^m − 1, 2^m being the largest power of two that is at most j. That mean uses only channels that come before channel j, so the decoder can compute it and no mean is stored, and it covers at least half of them, so it adds little of their independent noise to channel j. Mode 3 does the same separately for each of 12 groups of channels, channel j belonging to group (j mod 24) // 2. For a Neuropixels 1.0 probe with its 384 channels in channel order, a group holds the 32 channels that are sampled at the same moment. The modes are experimental and are not in the benchmark. In tests on its recordings, mode 3 raised the ratio of one Neuropixels AP-band recording with strong noise shared within sampling slots from 2.79 (the sampled choice of modes 0 and 1) to 3.34, and the mean modes added at most 2% on the others, where mode 1 already removes what a mean would. On values that lie on a grid they lowered the ratio by 19% to 29%. They were decoded at about 60% of the speed of mode 0. The measurements are in the benchmark repository's [explored/README.md](https://github.com/rly/ephys-lossless-compression/blob/main/explored/README.md). A decoder rejects modes that it does not know.

Mode 1 pays off when neighboring channels carry a common signal, and costs a few percent of the ratio when they do not. In the benchmark of [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression), with blocks of all channels up to 2000 samples long, it raised the compression ratio of three of four Neuropixels LF-band recordings by 17% to 38%, of a downsampled LFP recording by 10%, of three wideband recordings by 4% to 13%, of three of twelve Neuropixels AP-band recordings by 6% to 35%, and of five of six rescaled AP-band recordings from the Allen Institute for Neural Dynamics by 3% to 10%. On the other recordings it changed the ratio by between −24% and +2%. Chunks in mode 1 were decoded more slowly than in mode 0 on 42 of the benchmark's 51 multichannel recordings, by up to 27%.

`write_dataset` therefore chooses the mode itself, unless it is given one. It compresses the first chunk, and every 64th chunk after it, in modes 0 and 1, and it uses the mode that gave the smaller chunk until the next trial (`ModeSampler(modes=...)` tries other modes). This is `Deltazig.SAMPLED`, the default whenever the filters include deltazig, and `trial_every` sets the spacing of the trials. Because the better mode depends on the recording more than on the chunk, choosing it on every chunk instead compressed the benchmark's recordings at most 0.3% better. In the benchmark, where each 10-second segment was tried on its first chunk, the sampled choice raised the harmonic mean of the compression ratios from 3.29 to 3.46 on the Neuropixels AP band and from 3.95 to 4.71 on the LF band, and it lowered the median encoding speed by 14% and 17%. These figures overstate the cost of the trials at the default spacing. Each segment of the benchmark was only 10 or 20 chunks long, so one chunk in 10 or 20 was compressed in both modes. Estimated from the times of the two fixed modes on the same segments, the median encoding speed with one trial in 64 chunks is 7% (AP band) and 10% (LF band) lower than that of mode 0 alone. The trials account for about 1% of it, and the rest comes from mode 1, which is encoded more slowly than mode 0. Choosing the mode once per recording, from a trial on its first chunk, gave the same ratio as the sampled choice on 48 of the benchmark's 51 multichannel recordings, ratios 0.01% and 0.16% lower on two, and a 3.2% lower ratio on the third, on which the first segment favored mode 0 and the other two segments favored mode 1. `filters_meta=(bd.Deltazig.TIME,)` or `(bd.Deltazig.TIME_HAAR,)` fixes the mode, and `(bd.Deltazig.AUTO,)` makes `encode_chunk` and `write_dataset` try both modes on every chunk, which doubles the encoding time.

Blocks that span all channels are the fastest choice for reading whole chunks. In them, the inverse transform adds whole rows at a time, which the compiler vectorizes, and the blocks are already in the chunk's byte order, so no copy is needed after decompression. Blocks one channel wide compress about as well on AP-band data (and about 4% worse on LF-band data, where a one-channel block of a one-second chunk is only 5 kB) but decode about three times slower.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/deltazig-blocks-dark.png"><img src="docs/deltazig-blocks.png" alt="A chunk of 4 channels by 6 samples split into blocks one channel wide and into one block of all channels, with the position in memory of a sample and of the value it is subtracted from." width="800"></picture>

In both block layouts, the value of channel 2 at sample t3 (blue) is replaced by its difference from the same channel at sample t2 (orange). In blocks one channel wide, that value is the previous one in memory. In a block of all channels, it is one row back, so whole rows can be subtracted at a time.

The figures in this section are made from the benchmark page of [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) by its `scripts/readme_figures.py`.

Narrower blocks pay off when a reader decompresses only the blocks it needs, which `decode_slice` does. Reading one channel of ten one-second chunks of a Neuropixels AP-band recording took 105 ms with blocks of 2000 samples by all channels, 31 ms with 64-channel blocks and 18 ms with 16-channel blocks. The HDF5 filter pipeline always decompresses whole chunks, so reads through h5py do not get this benefit, and python-blosc2 (which b2h5py uses for such reads) cannot decode deltazig chunks.

When `write_dataset` is given no block shape, it uses `time_blocks(chunks)`: blocks that span all channels and are at most 2000 samples long, with a length that divides the chunk length (or blocks of nearly equal length when no divisor is close to 2000, as for a chunk length that is prime). Blosc2 extends a chunk to a whole number of blocks and compresses the extension as data, and an extended chunk is encoded and decoded more slowly than its size alone suggests. Blocks of 2000 samples by 128 channels, which extend a chunk of 30175 samples by 6%, were decoded 21% more slowly than blocks of 1775 samples, which divide it. Blocks of 2000 samples by all channels were among the fastest to encode and decode in a sweep of block lengths from 250 samples to whole chunks, on the recordings whose chunk length 2000 divides (16 to 384 channels at 20 and 30 kHz), and compressed within 0.2% as well as blocks of whole chunks. Arrays of one channel are the exception: a block of 2000 samples of one channel holds only 4 kB, and compressed about 6% worse than a block of the whole chunk.

## Contents

- `src/deltazig/`: the filter.
- `patches/0001-register-deltazig-filter.patch`: registers the filter in c-blosc2 under ID 37.
- `patches/0002-b2nd-fast-narrow-block-copy.patch`: an optional faster copy of decompressed blocks into the chunk, for blocks narrower than the chunk, turned on by the environment variable `B2ND_FAST_NARROW_COPY=1`. It speeds up reads of one-channel blocks by about 50% and is not needed for blocks that span all channels.
- `src/b2chunk.c`: functions that compress one chunk into the B2ND frame that the HDF5-Blosc2 filter stores, with a block shape and filter pipeline chosen by the caller, decompress a frame through the same calls as the filter, decompress a region of a frame from only the blocks that overlap it, and report the block shape that the filter chooses by itself.
- `python/blosc2_deltazig/`: a Python wrapper to write HDF5 datasets with the encoder, to point HDF5 at the plugin, and to compress and decompress single chunks without HDF5 (as the benchmark does).
- `build.sh`: builds everything from hdf5plugin 7.1.0's vendored copies of c-blosc2 (3.3.2), the HDF5-Blosc2 filter and lz4, with the two patches applied.

## Build and use

Build in a conda environment with h5py, HDF5, zstd and zlib from conda-forge:

```bash
./build.sh            # uses $CONDA_PREFIX for HDF5, zstd and zlib
pip install -e .
pytest tests
```

```python
import blosc2_deltazig as bd
bd.use_plugin()       # before h5py first touches a Blosc2 dataset; do not import hdf5plugin
import h5py

with h5py.File("x.h5", "w") as f:
    bd.write_dataset(f, "data", data, chunks=(30000, 384))   # blocks of 2000 samples x 384 channels
with h5py.File("x.h5", "r") as f:
    x = f["data"][:30000]
```

Datasets are written with direct chunk writes, because the HDF5-Blosc2 filter's settings can name neither extra Blosc2 filters nor a block shape. Reading works through the ordinary HDF5 filter pipeline. `data` can be a NumPy array or anything with a shape and a dtype that can be sliced, such as an h5py dataset in another file, which is then read one chunk at a time. If any chunk fails to be written, `write_dataset` deletes the dataset and raises the error, so a dataset is never left with chunks missing.

## Limitations

- **The filter ID is not registered.** ID 37 is the next free ID in c-blosc2's range for Blosc-registered filters but has not been assigned by the Blosc developers. Files written with deltazig can be read only with this build. Use them for benchmarking, not for data you share.
- **Not tested on native x86-64 hardware or on Windows.** The x86-64 tests ran under emulation, so x86-64 speed has not been measured, and on x86-64 the build compiles Blosc2's SSE2 shuffle only, without its AVX2 kernels, which probably makes it slower than an official Blosc2 build there. Chunks written on macOS, Linux arm64 and Linux x86-64 were byte-identical and were decoded identically on each of the others.
- **Direct chunk writes only.** Ordinary `h5py` writes, and so PyNWB, cannot choose deltazig until the HDF5-Blosc2 filter accepts extra filters in its settings. For the same reason, the settings stored with a dataset from `write_dataset` are those of plain Blosc2 (a byte shuffle and the codec), so a later write to the dataset through `h5py`, such as `d[:30000] = x`, compresses every chunk it changes without deltazig. The values stay correct, because each chunk records its own filters, but no warning is given, and the changed chunks are as large as with a byte shuffle and the codec alone. To change values in a deltazig dataset and keep deltazig, write the dataset again with `write_dataset`.

## Tests

`tests/test_roundtrip.py` writes data with several block shapes (time-major, one-channel, channel groups, padded blocks), item sizes and value ranges, in every mode, reads it back through HDF5, and checks it is unchanged, with the fast copy off and on. Rows of odd length, whose Haar transform leaves an unpaired value, are checked separately. Because both directions of the filter use the same stride and mode, a round trip cannot show that they are the right ones, so other tests compare sizes. They check that the difference is taken along time, in blocks that span all channels and in narrower blocks, and that mode 1 stores a signal shared by all channels once and is chosen for it by `Deltazig.AUTO`, which chooses mode 0 for independent channels. A test of modes 2 and 3 compares the filter's output with the rule written out in Python (through the size of the shuffled and compressed result), for rows of 1 to 385 channels, and checks that mode 2 stores a signal shared by all channels more compactly than mode 1, that mode 3 removes signals shared within the 12 groups, and that a `ModeSampler` given the modes chooses mode 3 for them. Another test checks that `write_dataset` tries both modes on every `trial_every`-th chunk and writes the chunks in between in the mode that won. Further tests check that a chunk decoded outside its B2ND array and a chunk with an unknown mode are rejected, that single chunks and regions of chunks (with edges inside blocks and spanning several blocks) are decoded correctly without HDF5, that frames with more than eight dimensions are handled, that the block shape computed by `default_blocks` is the one the HDF5-Blosc2 filter writes, and that `time_blocks` gives a block length that divides the chunk length (or nearly equal blocks when the chunk length is prime) and is what `write_dataset` uses by default. Other tests check that chunks of a dtype or rank that Blosc2 cannot compress, and block shapes that are not positive integers or exceed Blosc2's largest block, are rejected with a clear error, that the C encoder itself rejects more than 16 dimensions, that `write_dataset` deletes its dataset when a chunk fails, and that it reads its input one chunk at a time. Each test was checked by breaking the code it covers (the inverse transform, the stride, the mode check, the handling of chunks outside B2ND, the Haar transform, the predictor and groups of the mean modes, the choice of mode, the modes tried by `ModeSampler`, the schedule of trials, the fast copy, the block-shape search, the region's origin, the divisor search, the split of a prime chunk length, the default block shape, each input check, the rank check in C, the deletion after a failed write, the chunk-by-chunk read) and confirming that it failed.

## License

BSD 3-Clause, the license of c-blosc2 (see [LICENSE](LICENSE)). The patches modify c-blosc2, and `src/b2chunk.c` ports a function of HDF5-Blosc2, both copyright the Blosc Development Team. Their licenses are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
