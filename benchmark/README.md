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
uv run python -m benchmark.convolution_benchmark --memory   # writes results/convolution.json (with peak memory recordings)
uv run python -m benchmark.convolution_plot                 # writes images/<scenario>[_memory].svg

# single-threaded reference used by the "threading (workers>1)" take-home
uv run python -m benchmark.convolution_benchmark --memory --workers 1 --out results/convolution_single_worker.json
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

---

# Filter benchmark

Runtime/memory comparison of `edgeless`'s concrete filters (`gaussian_filter`, `uniform_filter`,
`gaussian_laplace`, `gaussian_gradient_magnitude`) against their `scipy.ndimage` counterparts. Where
the convolution suite sweeps the *kernel*, this one sweeps the **filter's own knob** — `sigma` for the
Gaussian (and its Laplacian / gradient magnitude), box `size` for the uniform — and overlays the three
dimensions (1-D / 2-D / 3-D) on a single figure per filter.

## Methods (six curves per figure)

Each filter is compared on the **identical** computation: a plain `mode='reflect'` pass, no
normalization. Under `mode='reflect'` edgeless's filters resolve `normalize=False` — a plain
separable convolution/correlation equal to `scipy.ndimage` (pinned by `tests/`, and re-checked at run
time with an `allclose` on the warm-up result) — so the gap is purely the implementation: edgeless's
parallel block-FFT engine vs ndimage's direct separable correlation (`gaussian`) / O(1)-per-sample
running-sum box (`uniform`) / sum of `d` separable order-2 Gaussian passes (`gaussian_laplace`, run
with the default `separable=True`, so both sides share the same `d`-pass structure) / root of the
summed squared `d` order-1 Gaussian passes (`gaussian_gradient_magnitude`).

One quirk for `gaussian_gradient_magnitude`, due to a **scipy bug**
([scipy#27349](https://github.com/scipy/scipy/issues/27349)): it does not forward `axes` to its
internal `gaussian_filter` calls, so (unlike its own `gaussian_laplace`) an `axes` subset *smooths*
the unfiltered batch axis. The ndimage call works around it with a full-length `sigma` that is 0 off
the filtered axes (scipy skips `sigma<=1e-15`), leaving the batch axis alone and computing the
identical result as edgeless. This can be dropped once scipy is fixed (a plain `sigma` will suffice).

| | edgeless | scipy.ndimage |
|---|---|---|
| `gaussian_filter` | `edgeless.gaussian_filter(…, mode="reflect")` | `ndi.gaussian_filter(…, mode="reflect")` |
| `uniform_filter` | `edgeless.uniform_filter(…, mode="reflect")` | `ndi.uniform_filter(…, mode="reflect")` |
| `gaussian_laplace` | `edgeless.gaussian_laplace(…, mode="reflect", separable=True)` | `ndi.gaussian_laplace(…, mode="reflect")` |
| `gaussian_gradient_magnitude` | `edgeless.gaussian_gradient_magnitude(…, mode="reflect")` | `ndi.gaussian_gradient_magnitude(…, mode="reflect")` |

**Colour encodes the library** (blue ndimage, red edgeless — as in the convolution plots), **line
style and marker the dimension** (solid ○ 1-D, dashed □ 2-D, dotted △ 3-D) — so the two curves of a
given library share a colour and the edgeless-vs-ndimage gap reads as the red-below-blue spread at
each dimension. The x-axis is the filter's natural per-axis knob; the derived 1-D kernel length is
recorded per point. Every dimension sweeps the **full** range — a kernel larger than the axis is fine
(reflect folds the signal and the two libraries still agree exactly), so the higher dimensions are
not truncated; only the per-library runtime early-stop (`--max-time`) trims a slow tail.

## Scenarios (equal total size, realistic shapes)

Each dimension's input holds the **same total number of elements** (`2**24`, 64 MiB float32), split
into a *realistic* `(batch, extent)` for that dimension rather than a shared batch and a derived
extent. `1024·16384 == 16·1024² == 1·256³ == 2**24`, so the total data — and the memory floor — match.

| dimension | input (fixed) | filtered axes | realistic as | sweep |
|-----------|---------------|---------------|--------------|-------|
| `1d` | `(1024, 16384)` | last 1 | many ~10⁴-long signals | σ 0.5…64 / size 3…513 |
| `2d` | `(16, 1024, 1024)` | last 2 | a stack of images | σ 0.5…64 / size 3…513 |
| `3d` | `(1, 256, 256, 256)` | last 3 | a single volume | σ 0.5…64 / size 3…513 |

Runtime scales with `sum(log2 extent)` over the filtered axes
(`14 / 20 / 24` for 1-D/2-D/3-D), the genuine cost of a separable filter doing `ndim` passes — but on
log-log the three still sit in one frame. Because the filters are **separable** (one 1-D `convolve`
per axis), every pass chunks over *all* the other axes: even the `batch=1` 3-D volume presents
~256·256 slices per pass, so edgeless's peak memory stays bounded by `chunk_bytes` in every
dimension, with no single-volume blow-up.

(Only the 3-D kernels exceed its 256-wide extent, at σ≥32 / size≥257 — reflect handles it and
edgeless still matches `scipy.ndimage` exactly there.)

## Results

From one `float32` run on all cores (`--max-time 2s`). Absolute times are machine-specific; the curve
*shapes* and the *ratios* are the point.

### Take-home

- **edgeless is faster across every filter and nearly every parameter**, because its FFT cost is
  **flat in kernel size** while `scipy.ndimage`'s direct / separable passes climb with it. For the
  Gaussian and its two derivative filters the lead grows from **~2×** at small kernels to **~20–70×**
  at large ones; the uniform box is the one modest case (ndimage's running sum is also ~flat, so it's
  **~1.5–3×**, from parallelism alone). The only case ndimage can edge it is a **1-D filter with a
  tiny kernel** (`size ≤ 5` / `sigma ≤ ~0.5`), where a direct pass can beat a single cold FFT.
- **ndimage is usually lighter on memory** (edgeless holds padded FFT buffers). Both footprints are
  essentially **flat in kernel size** — until the kernel outgrows the input extent, where edgeless's
  padded transform grows. The exception is the two **3-D derivative filters** (`gaussian_laplace`,
  `gaussian_gradient_magnitude`), where edgeless's flat ~150 MB drops *below* ndimage's growing
  footprint. (A very long 1-D signal also inflates edgeless's buffers, so ndimage can win on both
  memory and time for long signals with tiny kernels.)

### Gaussian

- **edgeless is flat in `sigma` while the kernel fits the extent; ndimage climbs steeply throughout.**
  ndimage does a direct separable correlation (cost grows with the kernel, `≈ 8σ` per axis), while
  edgeless's FFT cost is independent of `sigma` — until the kernel outgrows the axis, where reflect
  padding enlarges the transform so edgeless's curve climbs too. edgeless stays flat at **~35 ms**
  (1-D) / **~80 ms** (2-D) / **~105 ms** (3-D) over most of the sweep, rising only at the top where
  the padded transform grows (2-D to 202 ms at σ=64; 3-D to 251 ms).
- **edgeless wins at *every* `sigma` in all three dims** — even the smallest (σ=0.5: **1.7×** in 1-D,
  **2.3×** in 2-D, **3.0×** in 3-D) thanks to parallelization — and the lead explodes with `sigma` thanks to the FFT: at the largest point each
  dim reaches, **~71×** in 1-D (σ=64: 58 ms vs 4.1 s), **~37×** in 2-D (σ=32: 98 ms vs 3.7 s), **~14×**
  in 3-D (σ=16: 179 ms vs 2.5 s). ndimage early-stops past those (σ≥32 in 2-D, σ≥16 in 3-D).
- **Memory: ndimage is leaner (~64 MB ≈ the input) and flat; edgeless is flat too at ~85–90 MB**
  (~1.4× the input, its FFT buffers), comparable across all three dims thanks to the equal-total
  sizing and chunking — no single-volume blow-up even for the `batch=1` 3-D volume.

### Uniform

- **The box is cheaper per element on ndimage (a running sum, no FFT), but edgeless parallelises — and wins in every dimension here.**
  Both are roughly flat for moderate sizes, then rise at
  the top of the sweep where the 2-D/3-D kernels force a larger padded transform (edgeless) or an
  `O(size)` per-line window init (ndimage).
- **1-D: edgeless ~38–41 ms vs ndimage ~66–69 ms (~1.8×)** — the short 16384 axis over 1024 slices is
  exactly where edgeless's chunked, multithreaded FFT beats a single-threaded running sum.
- **2-D: edgeless wins ~1.8–3.4×** (size 3: 66 ms vs 227 ms; size 513: 139 ms vs 256 ms).
- **3-D: edgeless wins ~1.5–2.9×** throughout (size 3: 91 ms vs 261 ms; size 513: 248 ms vs 376 ms) —
  no crossover at this 256³ single-volume shape.
- **Memory: same picture as the Gaussian** — ndimage flat ~64 MB (≈ the input), edgeless flat
  ~85–90 MB across all three dims (its FFT buffers, kept bounded by chunking).

### Gaussian–Laplace

`gaussian_laplace` sums the order-2 Gaussian derivative over the spatial axes. scipy builds it as `d`
separable derivative passes, so — like the Gaussian — its cost climbs with the kernel while
edgeless's FFT stays flat. Both edgeless implementations are compared (scipy is the same either way).

- **Default `separable=True` wins at *every* `sigma`, in every dim** (the figure below). edgeless is
  flat — ~50 ms (1-D, after the cold first point) / ~145 ms (2-D) / ~385 ms (3-D) over most of the
  sweep, rising only where the padded transform grows — while scipy climbs: **1-D ~1.9× (σ=1) → ~34×
  (σ=32: 51 ms vs 1.7 s)**, **2-D ~1.8× (σ=0.5) → ~21× (σ=16: 154 ms vs 3.3 s)**, **3-D ~2.5–5.4×**
  where scipy still runs (it early-stops past σ=16 in 2-D, σ=4 in 3-D).
- **Memory (default `separable=True`): flat ~155 MB — the same behavior as `gaussian_gradient_magnitude`**
  (both keep two full-size buffers, the accumulator and the per-term scratch). ndimage grows with
  dimension (~65 / 129 / 193 MB for 1-D/2-D/3-D), so edgeless is heavier in 1-D/2-D but **leaner in
  3-D** (~150 vs 193 MB).
- **`separable=False` (one N-D convolution) is faster still in the common regime — but memory-bound.**
  One forward/inverse FFT instead of `d` beats the separable path by **~1.3× (1-D)**, **~2.1× (2-D)**
  and **~2–3.4× (3-D, small–moderate σ)**, and in **1-D it is also leaner** (~96 MB vs ~163 MB). The
  cost is memory: it holds the whole padded N-D spectrum, so the peak grows with the kernel — **2-D:
  234 → 575 MB** (vs separable flat ~159 MB) — and in **3-D it explodes once the kernel is large**: at
  σ=16 / 32 / 64 the single path needs **1.2 / 3.0 / 11.2 GB** (vs ~155 MB separable) and, thrashing,
  turns *slower* (σ=32: 1.8 s = 0.3×; σ=64: 9.5 s = 0.1× the separable path). Rule of thumb: prefer
  `separable=False` for 1-D/2-D and small–moderate 3-D kernels; keep the default for large 3-D kernels
  or tight memory.

### Gaussian gradient magnitude

`gaussian_gradient_magnitude` is the root of the summed squared order-1 Gaussian derivatives — the
same `d`-separable-pass structure as the default (separable) `gaussian_laplace` (order 1 instead of 2,
squared and rooted instead of summed), with no single-kernel variant since the square-sum-root is
non-linear. So, like the Gaussian and its Laplacian, scipy's cost climbs with the `≈8σ` kernel while
edgeless's FFT stays flat.

- **edgeless is flat in `sigma`; ndimage climbs steeply throughout.** edgeless holds **~58 ms** (1-D,
  after the cold first point) / **~140 ms** (2-D) / **~370 ms** (3-D) over most of the sweep, rising
  only at the top where the padded transform grows (3-D ~0.6–1.0 s for σ≥8).
- **edgeless wins at essentially every `sigma`, and the lead explodes with the kernel.** 1-D: from a
  near-tie at the smallest σ (σ=0.5: 67 ms vs 61 ms — the one point ndimage edges, edgeless's cold
  first point) to **~57× at σ=64 (60 ms vs 3.4 s)**. 2-D: **~2.3× (σ=0.5) → ~20× (σ=16: 147 ms vs
  3.0 s)**. 3-D: **~3.2× (σ=0.5) → ~5.3× (σ=4: 389 ms vs 2.1 s)**. ndimage early-stops past σ=16 (2-D)
  and σ=4 (3-D).
- **Memory: edgeless is flat (~150 MB) in every dim; ndimage grows with dimension** (~65 MB 1-D /
  ~129 MB 2-D / ~193 MB 3-D). edgeless's floor is higher than its Gaussian/uniform filters (~90 MB)
  because it holds two full-size buffers — the squared accumulator and the per-term scratch — but it
  stays flat in `sigma` and crosses *under* ndimage in 3-D (146 vs 193 MB).

### Figures

| | Runtime | Peak memory |
|---|---|---|
| Gaussian | ![gaussian runtime](images/filter_gaussian.svg) | ![gaussian memory](images/filter_gaussian_memory.svg) |
| Uniform | ![uniform runtime](images/filter_uniform.svg) | ![uniform memory](images/filter_uniform_memory.svg) |
| Gaussian–Laplace (separable) | ![gaussian_laplace runtime](images/filter_gaussian_laplace.svg) | ![gaussian_laplace memory](images/filter_gaussian_laplace_memory.svg) |
| Gaussian gradient magnitude | ![gaussian_gradient_magnitude runtime](images/filter_gaussian_gradient_magnitude.svg) | ![gaussian_gradient_magnitude memory](images/filter_gaussian_gradient_magnitude_memory.svg) |

## Reproduce

```bash
uv run python -m benchmark.filter_benchmark --memory   # writes results/filters.json (with peak memory)
uv run python -m benchmark.filter_plot                 # writes images/filter_<name>[_memory].svg
```

Useful flags: `--filters gaussian,uniform`, `--dims 2d,3d`, `--params 2,8` (override the sweep),
`--samples`, `--repeats`, `--max-time` (per-library early-stop), `--dtype {float32,float64}`,
`--workers`, `--memory`. Memory is measured the same way as the convolution suite (one fresh
subprocess per point sampling `/proc/self/statm`, Linux only; see [Memory](#memory) above).
