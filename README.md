# Bump generation

Generates training data for a bump hunter: smooth, falling background histograms with a
signal bump injected on top, Poisson-fluctuated, plus the true local significance (Z) of a
bump at every bin. These are the first two steps of the BumpNet pipeline (ANA-EXOT-2023-18).

## Setup

```bash
pip install -r requirements.txt   # numpy, scipy, pyyaml, tqdm
```

## Usage

Both steps read `config.yaml`:

```bash
python sample_functions.py --config config.yaml   # step 1 -> output/functions/
python generate.py --config config.yaml           # step 2 -> output/generated/
```

On the Geneva cluster, do not run these on the login node. Use a compute node instead:

```bash
srun --partition=shared-cpu --time=00:30:00 --mem=4G --cpus-per-task=4 python generate.py --config config.yaml
```

Set `generate.pool` to the number of CPUs you requested.

## What the steps do

**Step 1: `sample_functions.py`** For each function in `functions.py` (exponential, 1/x^n,
log, ...) it draws a random number of bins, x range and y range. It then fixes the function
parameters so the curve runs from `y_max` at the first bin down to `y_min` at the last.

**Step 2: `generate.py`** For each background histogram:

1. Pick a signal position (a bin) and a wanted significance Z from `z_range`.
2. Find the signal strength mu for which background + mu × signal has that Z. The Z comes
   from a Poisson likelihood-ratio test on the un-fluctuated histogram.
3. Poisson-fluctuate background + mu × signal. This gives the pseudo-data (`bin_content`).
4. Move a signal hypothesis over every bin, fit its strength to the pseudo-data and compute
   Z. This gives `true_z`, which is the target a network learns to predict from `bin_content`.

## Files

| File | Contents |
|---|---|
| `functions.py` | background functions and their `*_params` helpers |
| `signals.py` | signal shapes (gaussian, crystal_ball, voigt) |
| `workspace.py` | statistics for one histogram: signal shapes, sampling, likelihood fit, Z-scan |
| `sample_functions.py` | step 1 |
| `generate.py` | step 2 |

## Outputs

Every output is an `.npy` file with one entry per histogram. Histograms have different
lengths, so load them with `np.load(path, allow_pickle=True)`.

`output/functions/`: `background.npy`, `bin_edges.npy`, `names.npy`

`output/generated/`:

| File | Contents |
|---|---|
| `bin_content.npy` | pseudo-data (integer counts per bin) |
| `true_z.npy` | Z of a signal hypothesis at each bin |
| `background.npy` | the smooth background the data were drawn from |
| `signal_shape.npy` | normalised injected signal (multiply by mu to get the counts) |
| `wanted_z_and_mu.npy` | `[wanted Z, mu]` for each histogram (mu = 0: no signal) |
| `bin_edges.npy`, `names.npy` | binning and names |

Quick look:

```python
import numpy as np, matplotlib.pyplot as plt
d = "output/generated"
data, bkg, z, edges = (np.load(f"{d}/{f}.npy", allow_pickle=True)[0]
                       for f in ["bin_content", "background", "true_z", "bin_edges"])
fig, (a, b) = plt.subplots(2, sharex=True)
a.stairs(data, edges, label="data"); a.stairs(bkg, edges, label="background"); a.set_yscale("log"); a.legend()
b.stairs(z, edges); b.set_ylabel("Z")
plt.show()
```
