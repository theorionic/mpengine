# mpengine: on-device inference for the memory-pool LM

A Rust inference engine for laptops and phones. This first version runs on
the CPU (AVX2 + FMA on x86-64, NEON on aarch64, plain Rust elsewhere). The
pool's value rows are read from RAM or straight from disk while the CPU
works. GPU / NPU back ends come later (see "Next").

```
cargo build --release                       # add --features uring for io_uring on Linux
mpe convert model.msgpack --out m368/       # Flax params + <file>.config.json -> engine format
mpe generate m368/ --tokenizer tokenizer.json --prompt "The history of" -n 100 --rep 1.3
mpe check m368/ --ref ref/                  # compare with the JAX model (tools/reference.py)
mpe bench-pool m368/ --cold --modes mmap,pread,direct --io-threads 1,4,16,32
mpe bench-kernels [--cpu 7 | --pool 8]      # int8 kernel speed per core / through the thread pool
MPE_PROFILE=1 mpe generate ...              # time per kind of work and per matrix shape
```

Options for `generate`, `check` and `bench-pool`:

| option | meaning |
|---|---|
| `--pool-mode` | `ram`, `mmap` (default), `pread`, `direct` (O_DIRECT), `uring`, `uring-direct` |
| `--io-threads N` | parallel reads for `pread` / `direct` (default 16) |
| `--cache-rows N` | row cache in front of the disk (N rows; 512 B each for the 368M model) |
| `--spec lead:width,..` | speculative routing: predict memory layer L's rows at the input of layer L - lead, `width` rows per head |
| `--spec-prefetch` | start reading the first `--spec` arm's rows early (`Pool::prefetch`) |
| `--cold` | drop the pool file from the page cache first (no root needed) |
| `--prefill-threads N` | threads for prompts (default: all cores; `--threads` is for decode, default: the fastest cores) |
| `--threads N`, `--no-populate`, `--no-prefetch`, `--no-overlap`, `--trace f.u32` | compute threads; don't pre-read weights; no mmap page hints; read the pool after the FFN; record routing |

A model split into several msgpack files is converted by pointing `convert` at
the folder that holds them:

```
mpe convert model/ --out engine/ --dtype q8     # reads model/*.msgpack and model/model.config.json
```

## Slab models

The slab models (compressed attention plus slab memory in some layers) use the
same commands; `convert` writes `slabs.bin` (one row of key and value after
another, slab by slab) and `keys.q8` (an int8 copy of the keys) instead of a
pool.

```
mpe convert model.msgpack --out coder/ --dtype q8
mpe generate coder/ --tokenizer tokenizer.json --prompt "def add(a, b):" -n 100
mpe generate coder/ ... --slab-rows 32     # row read: 32 rows of each picked slab
```

`--slab-rows N` ranks the rows of each picked slab with the int8 keys held in
RAM, then reads only the best N rows (exact keys and values) from `slabs.bin`.
Without it every row of the picked slabs is read. On a small test model
trained to end on 32-row reads this cost 0.005 loss; the released large
models were not trained that way, and their loss with row reads has not been
measured. The slab router is the trained one. Removing the int8 copy with a distilled head that points at rows is open work: one small test with a learned per-row index did not beat simply compressing the keys.

The slab pool is read through a memory map, so it can stay on disk. Attention
keeps only a small latent cache (a few MB per 4k tokens). One sequence never
overflows a slab, so the training-time slab capacity limit does not apply.

## Layout

| file | what |
|---|---|
| `src/format.rs` | model directory: `model.json`, `weights.bin` (64-byte aligned, matrices as [out, in] rows, q/k/v fused, mmapped), `pool.bin` (one row every `row_stride` bytes, so no row crosses a 4 KiB page) |
| `src/msgpack.rs` | reads Flax msgpack params (incl. chunked arrays and training checkpoints) without Python |
| `src/kernels.rs` | bf16 / f32 dot products, 4x4 f32 tiles, axpy (AVX2, NEON, scalar), LayerNorm, fast tanh / exp, softmax |
| `src/q8.rs` | int8 weights packed in 4-row groups, SDOT-by-element (NEON) and AVX2 kernels for 1 and 4 tokens |
| `src/vk.rs`, `shaders/`, `src/bin/vkbench.rs` | Vulkan compute (feature `vulkan`): int8 matvec, CPU vs GPU bandwidth bench |
| `android/` | `nnapi_bench.c` (NNAPI int8 at the model's shapes), `probe/fastrpc_probe.c` (cDSP session check) |
| `src/threads.rs` | persistent spin-then-park thread pool (~100 parallel loops per token) |
| `src/model.rs` | forward pass with KV cache, product-key routing, speculative routing |
| `src/pool.rs` | pool row reads: modes, row cache, async `request` / `wait`, `prefetch` |
| `tools/reference.py` | JAX reference outputs and the tiny test fixtures in `tests/fixtures/` |

Routing weights (router, sub-keys) stay f32, as in `memory_pool_model/export.py`.
Other matrices are bf16 by default (`--dtype f32` for exact checks).

## How the pool is read

For each token, a memory layer's router picks `pool_heads * top_k` rows (32
for the 368M model). `Pool::request` starts those reads and returns at once.
The model then computes the layer's FFN and gate, and `Pool::wait` hands
over the rows. Inside one request, rows are deduplicated, sorted and read in
parallel (I/O threads, or one io_uring submit). Rows already in the row cache
are copied, and rows that a prefetch is still reading are waited for one by
one, not read twice. A request the model is blocked on goes ahead of
queued prefetch reads.

## Results (2026-10-19, this dev VM: 4 vCPU AMD EPYC, cloud disk, 7.9 GB RAM)

The VM is noisy: whole-token times vary by ±30% between identical runs.
Compare the disk-wait numbers, not single ms/token values.

**Correctness.** With `--dtype f32` the engine matches the JAX model.
* 368M model (`pool_768x12_cm2`): logit error 5e-5, identical next-token
  loss (2.1497), 100% identical pool slots. Holds for the whole prompt at
  once and token by token through the KV cache.
* Tiny fixtures (learned and rotary positions, pool replacing or next to
  the FFN, summed and concatenated heads): error ≤ 3e-6 in every pool mode
  (`cargo test`).
* bf16 weights and pool: same top-1 token on 82/82 positions, loss
  2.1529 (+0.003).

**Speed, 368M model, pool in RAM:** ~14–22 ms/token decode (p50 12–18 ms),
bound by reading ~200 MB of bf16 weights per token.

**Cold pool reads** (`bench-pool --cold`, 32 random rows per request, one
request at a time):

| mode | mean | p50 |
|---|---|---|
| mmap, no hints | 8.7 ms | 7.6 ms |
| mmap + MADV_WILLNEED for all rows first | 1.7 ms | 1.35 ms |
| pread, 1 / 4 / 16 / 32 threads | 14.4 / 3.8 / 1.9 / 1.4 ms | 12.3 / 2.8 / 1.4 / 0.81 ms |
| O_DIRECT, 1 / 32 threads | 7.8 / 1.35 ms | 6.6 / 0.89 ms |

One random read on this disk takes ~450 µs. Issuing a token's reads together
is worth ~10x, and the disk tops out near 23k rows/s.

**In generation**, cold pool, with the reads overlapping the FFN: mmap+hints
and O_DIRECT run at RAM speed (22.3 / 22.5 vs 22.2 ms/token). Plain mmap
without hints costs +11 ms/token.

**Without an FFN to hide behind** (`--no-overlap`, like the project's default
`memory_ffn=False` models), exposed pool time per token:

| mode | no prefetch | `--spec 0:16 --spec-prefetch` |
|---|---|---|
| mmap | 5.8 ms | 1.55 ms |
| pread, 32 threads | 1.9 ms | 0.72 ms |
| O_DIRECT, 64 threads, 64k-row cache | 2.7 ms | 1.45 ms |

Speculative routing costs ~0.4–1.5 ms per token on this VM.

**Routing locality** (254-token sample):
* Only 7–12% of rows are read again within one text.
* Rows almost never share a page (13,783 pages for 14,676 rows), so the OS
  page cache keeps 4 KiB for each 512-byte row. A row cache keeps 8x more
  rows in the same RAM.
* The router of layer L applied to the input of layer L predicts 56% of the
  rows L reads; with 2x / 4x as many rows, 72% / 83%. Each layer of extra
  lead loses accuracy (lead 1: 38%, lead 2: 26%).

## Results on a phone (2026-10-19: Xiaomi Mi 10i, Snapdragon 750G / SM7225, 2x A77 + 6x A55, Adreno 619, Hexagon 694 with HTA, 5.4 GB RAM, Android 16)

Build: copy `.cargo/config.toml.example` to `.cargo/config.toml`, point the
linker at your NDK (28 here), then `cargo build --release --target aarch64-linux-android`. Push the binary and the model directory to
`/data/local/tmp/mpe/` and run it from `adb shell`. Decode runs on the
fastest cores (2 here), prompts on all cores (`--threads`, `--prefill-threads`).

**368M model, int8 weights (`--dtype q8`, 117 MB), pool on flash (mmap), 128-token prompt:**

| step | prompt (tok/s) | decode (ms/token) |
|---|---|---|
| bf16 weights, row-at-a-time kernels | 175 (2 thr) / 265 (8 thr) | 20.4 |
| int8 weights | 186 / 265 | 14.4 |
| fast tanh / exp (GELU was a libm call per value) | 345 / 335 | 13.9 |
| int8 rows packed in 4-row groups (`q8.rs`, by-element SDOT) | 399 / 468 | 12.2 |
| tiled attention and routing, parallel quantize / layer norm | 448 / 535 | 12.8 |
| separate pools: decode on big cores, prompts on all (default) | **~490** | **~12-14** (40-80 tokens of context) |

So prompts run **~2.8x** faster and decode **~1.5x** faster than the first
phone run. Decode reads ~117 MB of weights per token at ~9-10 GB/s; the
memory bus is the limit (see below).

* **Correct on device.** The NEON kernels match the JAX reference to 2e-6
  (`mpe check`, f32 fixtures); the lib unit tests also pass on the phone.
* **int8 accuracy** (host, 201-token JAX reference): next-token loss 3.1458
  vs 3.1477 (bf16 3.1410, f32 3.1477 exact). The same pool rows are read for
  76-83% of reads (bf16: 94-97%). Facts live in those rows: check on a
  recall test before relying on int8.
* **Per-core speed of the int8 kernel** (`mpe bench-kernels`): 41 G
  multiply-adds/s on an A77 (about 60% of its peak), 8 on an A55, ~130 for
  the whole CPU. Two A77s together reach 187 in a dual run, so the
  in-model 73 G/s still has headroom (scheduling of the little cores).
* **CPU, GPU and NPU share one memory bus** (`vkbench`, int8 FFN weights
  of 12 layers):

  | device | bandwidth |
  |---|---|
  | CPU, 2 threads | 11.8 GB/s |
  | GPU, Vulkan | 5.5 GB/s |
  | both at once | 10.6 GB/s (GPU 3.4 + CPU 7.1) |

  Decoding one token is bound by reading the weights, so running the GPU
  or NPU next to the CPU cannot make it faster. A Vulkan submit round trip
  costs 124 µs.
* **NPU through NNAPI** (`android/nnapi_bench.c`, int8 1x1 convolutions at
  the model's shapes): qti-hta and qti-dsp reach 54-177 G multiply-adds/s at
  128 tokens with ~0.7-1 ms per call; qti-gpu does not support them.
  Its arithmetic (one 8-bit scale per activation tensor, output re-rounded
  to 8 bits) costs accuracy: emulating it for the FFN alone raised the loss
  from 3.148 to **3.267** and changed 56-80% of the pool reads. Not used.
* **Our own code on the cDSP** would keep the engine's int8 format (no loss).
  FastRPC sessions open from a plain process and unsigned mode is accepted
  (`android/probe/fastrpc_probe.c`). Building the DSP side needs the
  official Hexagon SDK (Qualcomm account); not done here.

## Limits

* This VM's disk is a cloud volume capped at ~23k reads/s. Phone UFS and
  laptop NVMe flash serve many more reads per second at lower latency, so
  the trade-offs (prefetch width, thread count) must be re-measured there.
* `uring-direct` ignores prefetch hints; host-pool runs (values in
  `values.npy`) can't be converted yet; context is capped at the model's
  `max_len`; one sequence at a time.

## Next

1. The cDSP with the official Hexagon SDK: int8 HVX matmuls for prompts,
   running next to the CPU (prompts are compute-bound, so this adds speed).
2. int4 weights for decode (bound by weight bytes: ~1.6-1.8x fewer bytes).
3. Better use of the little cores in prompts (in-model 73 vs ~130 G/s).
4. Laptop GPUs (Vulkan / Metal) for prompts; integrated GPUs share the
   memory bus, so decode stays on the CPU there too.
5. A pool layout that puts rows often read together on the same page, and
   a row cache kept across sessions.
