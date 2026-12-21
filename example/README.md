# Examples

Three runnable demos of `edgeless`, one per dimensionality, each highlighting a feature that a plain
convolution does not give you: border-aware (normalized) smoothing, invalid-sample masking, native
channel/batch axes, and FFT speed over `scipy.ndimage`.

```bash
uv run python example/example.py      # runs all three, (re)writes the figures below into images/
```

Each demo is a `main_*` function in [example.py](example.py); the three figures are regenerated in
[images/](images/).

## 1. 1-D normalized blur, border artifact & `invalid_mask`

![1-D normalized smoothing](images/signal_1d.png)

A noisy sine (`1 + 0.8·sin`, Gaussian noise) with a handful of **aberrant spikes**. The bottom panel
zooms on the right border, where the clean signal keeps rising but there is no data past the edge, so
every policy must guess — and they guess differently:

- **`mode="constant"` (zero-padding)** counts the outside as 0, pulling the edge down, classic
  border *darkening*.
- **`mode="reflect"`** (scipy.ndimage's default) mirrors the data, so just past the edge it "sees" a
  decrease and **flattens to ~zero slope**, missing the rising trend.
- **the edgeless default** (`mode="ignore"` + normalize) invents nothing: it re-weights by the kernel
  mass that overlaps the data, i.e. averages only the interior ("past") samples, so it **lags behind**
  the rise. It makes no symmetry assumption and generalizes to holes/masks (below).

reflect and ignore end up at a similar *level* here (neither can recover data that isn't there), but
differ at the very tip — reflect goes flat, ignore keeps climbing (though slower) — while only `constant` darkens.

The top panel passes `invalid_mask=...` to mark the spikes: they are dropped and filled from valid
neighbours (green), instead of leaking into the result as bumps (orange) — the same re-weighting the
border gets, is applied to holes in the interior.

## 2. 2-D blur on an image — channels & border artifact

![2-D border-aware blur](images/dog_blur.png)

A large Gaussian blur of an RGB image. The channel axis is handled by **leaving it out of `axes`**:
`gaussian_filter(image, sigma=15, axes=(0, 1))` convolves only the two spatial axes and treats the
channel axis as a *batch* axis, so each channel is filtered independently. Only `mode` differs
between the two blurred panels: `constant` bleeds a dark halo in from the borders, while the
normalized default keeps the edges at their true brightness. (An `invalid_mask` would fill
dead-pixel / saturated regions the same way as for 1D examples.)

## 3. Batched 3-D spot detection (LoG) vs `scipy.ndimage`

![Batched 3-D LoG spot detection](images/log_spots.png)

A stack of **5 anisotropic volumes** `(5, 50, 300, 300)` with bright `~6×18×18` blobs
(`sigma=(2, 6, 6)`, anisotropy 1/3). Spots are found with **`edgeless.gaussian_laplace`** — a
Laplacian of Gaussian, the sum over the spatial axes of the order-2 Gaussian derivative along each
axis (the same thing as `scipy.ndimage.gaussian_laplace`). Bright blobs become strong *minima* in the LoG response (middle panel), detected and circled on the right.

The whole batch is handled in a **single** `gaussian_laplace` call with `axes=(1, 2, 3)`: axis 0 is a
batch axis that edgeless chunks and runs across cores, and the FFT cost is **flat in kernel size**
(scipy's separable passes instead grow with the kernel, here `17×49×49` voxels). `gaussian_laplace`
has two implementations: the default **separable** one (a `gaussian_filter` pass per spatial axis,
summed) and, with **`separable=False`**, a single N-D convolution with the full LoG kernel — faster
still (it transforms the data once instead of ~d times), at the cost of more memory. Against one
equally-batched, single-threaded `scipy.ndimage.gaussian_laplace`, on this machine:

| implementation | time | vs scipy |
| --- | --- | --- |
| edgeless, separable (default) | `493 ms` | 5.0× |
| edgeless, `separable=False` (single N-D) | `233 ms` | 10.6× |
| `scipy.ndimage.gaussian_laplace` | `2461 ms` | 1× |

The bigger the blobs, the wider the lead. Absolute times are machine-specific; the ratio is the point.

edgeless matches scipy's LoG (same default padding `mode="reflect"`). With `mode=None`, it uses a mix of border-aware filtering with reflect-padded derivative axes. As this is neither better nor worse than "reflect" padding for blob detections, edgeless default padding mode is "reflect" for `gaussian_laplace`.
