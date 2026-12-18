# Convolution benchmark

Runtime comparison of `edgeless.convolve` against scipy's convolution backends. Each scenario fixes a
large input and **sweeps the kernel size** (the x-axis), isolating how runtime scales with the
kernel: direct convolution climbs as `k^d`, FFT-based convolution stays ~flat.

## Methods (nine curves per figure)

| curve | backend | boundary |
|-------|---------|----------|
| `signal_fft.constant` | `scipy.signal.fftconvolve(mode="same")` | zero-pad |
| `signal_fft.reflect` | `np.pad(mode="symmetric")` + `scipy.signal.fftconvolve(mode="valid")` | reflect |
| `signal_fft.normalize` | `fftconvolve(data) / fftconvolve(ones_like(data))` | zero-pad + normalize |
| `ndimage.constant` | `scipy.ndimage.convolve` / `convolve1d` | zero-pad |
| `ndimage.reflect` | `scipy.ndimage.convolve` / `convolve1d` | reflect |
| `ndimage.normalize` | `ndi.convolve(data) / ndi.convolve(ones_like(data))` | zero-pad + normalize |
| `edgeless.constant` | `edgeless.convolve` | zero-pad |
| `edgeless.reflect` | `edgeless.convolve` | reflect |
| `edgeless.normalize` | `edgeless.convolve(normalize=True)` | zero-pad + normalize |

Colour encodes the library (signal_fft / ndimage / edgeless), line style the variant (solid = constant,
dashed = reflect, dotted = normalize). The three `*.normalize` curves compute the **same** result; the
`signal_fft`/`ndimage` ones are the naive baseline — a second convolution of an all-ones weight map,
then a division — while `edgeless` precomputes the normalization in a single call. The ndimage curve uses `convolve1d` for 1-D kernels and
`convolve` otherwise. `signal_fft.reflect` shows the common "roll your own boundary" pattern: since
`fftconvolve` only zero-pads, the input is reflect-padded by hand (numpy `symmetric` == ndimage
`reflect`) and the `"valid"` region is kept — an extra full-size copy that costs time and memory.

## Scenarios

| scenario | input (fixed) | kernel |
|----------|---------------|--------|
| `1d` | `(1_000_000,)` | 1-D, 3 … 2047 |
| `2d` | `(1024, 1024)` | 2-D, 3 … 257 |
| `3d` | `(128, 128, 128)` | 3-D, 3 … 33 |
| `batch1d` | `(8, 8, 8, 16384)` | 1-D along last axis |
| `batch2d` | `(8, 8, 512, 512)` | 2-D on last two axes |

## Results

Numbers below are from one `float32` run with 16 worker threads (`--workers 16`, all cores on this
machine; `--max-time 4s`, which is why the `ndimage` curves stop early once they get too slow).
`edgeless` spends that budget on two levels of parallelism — whole blocks of batch slices convolved at
once, with the cores left over handed to the FFTs themselves (see [workers](#take-home--threading-workers1)
below). Absolute times are machine-specific; the *shapes* of the curves and the *ratios* between
methods are the point. In every plot, colour = library (grey signal_fft / blue ndimage / red edgeless)
and line style = variant (solid constant, dashed reflect, dotted normalize).

### Take-home — computation

- **Direct convolution only wins for tiny kernels.** `ndimage`'s cost grows as `k^d` and blows past
  the 4 s cap quickly (2-D stops at `k=65`, 3-D at `k=13`, batched-2-D at `k=17`), while every FFT
  method stays essentially **flat** in kernel size.
- **The crossover kernel shrinks fast with dimension.** FFT overtakes direct at roughly `k≈63` in
  1-D, `k≈5` in 2-D, `k≈7` in batch-1-D (they are already tied at `k=3`), and at `k=3` in 3-D and
  batch-2-D — i.e. in ≥3-D or batched work, FFT wins at every useful kernel size.
- **`edgeless` is the fastest FFT backend, and its lead grows with dimensionality / batching.** Versus
  `scipy.signal.fftconvolve` at the largest kernel: ~on par in 1-D, **2.2×** (2-D), **4.0×** (3-D),
  **2.4×** (batch-1-D), up to **4.2×** (batch-2-D) — from parallel block + FFT execution plus
  chunking over the batch axes.
- **Reflect is a modest, flat surcharge in `edgeless`** — equal to constant in 1-D (~1.0×), ~1.2–1.3× in
  the batched cases, and ~1.4× (2-D) to ~1.9× (3-D) where the larger padded transform dominates — but
  still cheap and still flat in kernel size. The "roll your own" `signal_fft.reflect` (manual pad +
  `valid`) is far pricier: **2.4–5× `edgeless.reflect`**, and within the signal_fft family it costs 27 ms
  vs 16 ms for plain zero-pad in 2-D at `k=257`.
- **Normalization is now essentially free.** It runs a second (weights) convolution, but reuses the
  same plan/buffers so it lands within **~5% of a plain `edgeless` call everywhere** — including dense 3-D,
  where it used to cost ~2× — and stays flat, far below direct at any non-trivial kernel.

### Take-home — threading (workers>1)

`workers` is a single thread budget `edgeless` spends on two levels at once: it convolves up to
`workers` **blocks** of batch slices in parallel, and hands whatever cores are left (e.g. a single
image/volume with one block, or fewer blocks than workers) to the **FFTs** themselves. Comparing the
16-worker run here against the single-threaded run (`--workers 1`) at the largest kernel:

| scenario | `edgeless.constant` speedup (16 vs 1) | why |
|----------|-----------------------------------|-----|
| `1d` | **1.07×** | one 1-D transform — little to split |
| `2d` | **2.4×** | multithreaded FFT over a single 2-D transform |
| `3d` | **2.8×** | more axes ⇒ more independent 1-D transforms to spread |
| `batch1d` | **1.8×** | many blocks run in parallel |
| `batch2d` | **2.6×** | blocks in parallel *and* multithreaded per-slice FFTs |

- **`workers>1` pays off for multi-dimensional and/or batched work** (2-D/3-D and the batch
  scenarios), where there are either several independent transforms (a batch axis) or a single
  multi-axis transform to split across cores — exactly the cases where `edgeless` opens its largest lead
  over the single-threaded `scipy` backends.
- **Plain 1-D is essentially free of it** (~1.07×): a lone 1-D FFT with no batch axis has almost
  nothing to parallelize, so pinning `--workers 1` costs little there.
- Speedups are sub-linear in 16 (memory bandwidth, FFT-thread overhead, the serial pad/output
  copies), but consistent across kernel sizes — the parallelism scales the flat FFT cost down, it
  does not change the curve shape.

### Take-home — memory

- **`ndimage` is the most memory-frugal at small kernels** (≈ the output: ~4 MB in 2-D, ~8 MB in
  3-D), though its footprint also climbs with the kernel.
- **Among FFT methods, `edgeless` stays the leanest and flat, thanks to chunking.** On large/batched
  inputs it uses far less than `scipy.signal`, which pads and transforms the whole array at once —
  batched-2-D at `k=129`: `edgeless` **≈145 MB** vs `signal_fft.constant` **≈441 MB (~3×)** and
  `signal_fft.reflect` **≈742 MB (~5×)**.
- **Block parallelism trades some memory for speed in the heavily-chunked case.** Convolving several
  blocks at once keeps several chunks resident, so `edgeless`'s batched-2-D peak sits higher than a
  one-block-at-a-time run would (~145 MB vs ~90 MB) — still flat in kernel size, and still 3–5×
  under `scipy.signal`. The non-batched scenarios (single block) are unaffected: 1-D ~29 MB, 2-D
  ~32 MB, 3-D ~63 MB.
- **The manual reflect-pad (`signal_fft.reflect`) is the heaviest everywhere** and grows with the kernel
  (its explicit padded copy) — the memory cost of bolting a reflect boundary onto `fftconvolve`.
- **`edgeless` normalization barely adds memory** over plain `edgeless` (buffer reuse): batched-2-D 145 MB
  vs 145 MB, despite running a second (weights) convolution.

**Net:** `edgeless` gives the flat FFT scaling with the lowest memory among FFT methods, plus built-in
boundary modes and normalization. `ndimage` is preferable only for very small kernels (lowest memory,
fastest there), and `scipy.signal` matches `edgeless` on time/memory only in plain 1-D.

### Figures

Each row is one scenario: runtime (left) and peak memory (right) vs kernel size, both log-log.

#### 1D — input `(1_000_000,)`, 1-D kernel
| Runtime | Peak memory |
|---|---|
| ![1D runtime](images/1d.svg) | ![1D memory](images/1d_memory.svg) |

#### 2D — input `(1024, 1024)`, 2-D kernel
| Runtime | Peak memory |
|---|---|
| ![2D runtime](images/2d.svg) | ![2D memory](images/2d_memory.svg) |

#### 3D — input `(128, 128, 128)`, 3-D kernel
| Runtime | Peak memory |
|---|---|
| ![3D runtime](images/3d.svg) | ![3D memory](images/3d_memory.svg) |

#### Batch 1D — input `(8, 8, 8, 16384)`, 1-D kernel on the last axis
| Runtime | Peak memory |
|---|---|
| ![batch1d runtime](images/batch1d.svg) | ![batch1d memory](images/batch1d_memory.svg) |

#### Batch 2D — input `(8, 8, 512, 512)`, 2-D kernel on the last two axes
| Runtime | Peak memory |
|---|---|
| ![batch2d runtime](images/batch2d.svg) | ![batch2d memory](images/batch2d_memory.svg) |

## Reproduce

```bash
uv run python -m benchmark.benchmark_convolution --memory   # writes results/convolution.json (with peak memory recordings)
uv run python -m benchmark.plot_convolution                 # writes images/<scenario>[_memory].svg

# single-threaded reference used by the "threading (workers>1)" take-home
uv run python -m benchmark.benchmark_convolution --memory --workers 1 --out results/convolution_single_worker.json
```

Useful flags: `--scenarios 2d,3d`, `--kernel-sizes 3,9,33`, `--input-size`, `--samples`,
`--repeats`, `--max-time` (per-method early-stop), `--dtype {float32,float64}`, `--workers`,
`--memory`.

## Memory

With `--memory`, each method's peak working memory is recorded alongside its runtime and plotted as
`images/<scenario>_memory.svg`. Each measurement runs the method once in a **fresh subprocess**
(so a heavy method can't pollute a later one's reading) while a background thread samples the process
RSS (`/proc/self/statm`); the reported figure is `peak - rss_before`, the extra resident memory the
call needed. Sampling the current RSS — rather than `resource.getrusage`'s high-water `ru_maxrss` —
is what lets light methods register: the ~100 MB transient from importing numpy/scipy would
otherwise mask any smaller working set. It also captures the numpy/FFT allocations that
`tracemalloc` misses. **Linux only** (needs `/proc/self/statm`); elsewhere the peak is recorded as
`null` and no memory figure is drawn. Expect the FFT methods (and especially `signal_fft.reflect`,
with its explicit padded copy) to sit well above `ndimage`.

## Caveats

- **Threading**: `edgeless` spreads one `--workers` budget (all cores by default, `--workers` to pin)
  over both parallel blocks and multithreaded FFTs, while `scipy.ndimage` and
  `scipy.signal.fftconvolve` run single-threaded out of the box. The curves show each backend *as
  used by default*, not a single-thread-normalized comparison.
- Kernels are non-negative (normalized convolution assumes this); values are otherwise irrelevant to
  runtime. Correctness is covered by `tests/`, not here — this suite only times and memory.
- Default dtype is `float32`.
