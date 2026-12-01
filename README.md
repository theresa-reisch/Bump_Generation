# Bump Generation

This code makes the training data for a "bump hunter": a neural network that looks for
a new particle as a small bump on top of a smoothly falling mass spectrum.

It makes simulated histograms in two steps:

1. **Backgrounds** (`sample_functions.py`) draws smooth, falling curves (exponentials,
   1/x^n, ...) with random ranges and numbers of bins. These play the role of the
   Standard Model background.
2. **Pseudo-data** (`generate.py`) adds a signal bump of a chosen significance on top
   of each background and applies random Poisson fluctuations, as in a real counting
   experiment. Then, for every bin, it computes how significant a bump at that position
   would be. This per-bin significance `true_z` is what the network learns to predict.

These are the first two steps of the BumpNet analysis (ATLAS, ANA-EXOT-2023-18).

---

## 1. Get the code

```bash
git clone https://github.com/theresa-reisch/Bump_Generation.git
cd Bump_Generation
```

## 2. Set up Python

You need Python 3.9 or newer. Make a separate environment so nothing clashes with
other projects.

With **venv** (comes with Python):

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install matplotlib            # only needed for plotting
```

Or with **conda**:

```bash
conda create -n bumpgen python=3.11 numpy scipy pyyaml tqdm matplotlib
conda activate bumpgen
```

Next time you open a terminal, run only the `activate` line again.

## 3. Run

All settings are in `config.yaml`. Run the two steps in order:

```bash
python sample_functions.py --config config.yaml   # step 1 -> output/functions/
python generate.py --config config.yaml           # step 2 -> output/generated/
```

Step 2 is the slow one. With the default settings (2000 histograms on 4 processes) it
takes a few minutes. Set `pool` in `config.yaml` to the number of CPU cores you want to
use. For a quick first test, use fewer histograms:

```bash
python sample_functions.py --config config.yaml --number_of_samples 50
python generate.py --config config.yaml --number_of_samples 100
```

> **On a computing cluster:** do not run these on the login node. Run them on a compute
> node instead. On the Geneva (SLURM) cluster, for example:
> `srun --partition=shared-cpu --time=00:30:00 --mem=4G --cpus-per-task=4 python generate.py --config config.yaml`

## 4. Look at the output

Each output file is a NumPy `.npy` file with one entry per histogram. The histograms
have different numbers of bins, so load them with `allow_pickle=True`:

```python
import numpy as np
import matplotlib.pyplot as plt

d = "output/generated"
i = 0   # which histogram to plot
data   = np.load(f"{d}/bin_content.npy", allow_pickle=True)[i]
bkg    = np.load(f"{d}/background.npy", allow_pickle=True)[i]
z      = np.load(f"{d}/true_z.npy", allow_pickle=True)[i]
edges  = np.load(f"{d}/bin_edges.npy", allow_pickle=True)[i]
wanted_z, mu = np.load(f"{d}/wanted_z_and_mu.npy", allow_pickle=True)[i]

fig, (top, bottom) = plt.subplots(2, sharex=True, figsize=(7, 6))
top.stairs(data, edges, label="pseudo-data")
top.stairs(bkg, edges, label="true background")
top.set_yscale("log")
top.set_ylabel("events")
top.set_title(f"injected signal: Z = {wanted_z:.1f}, mu = {mu:.0f} events")
top.legend()
bottom.stairs(z, edges)
bottom.axhline(0, color="grey", lw=0.5)
bottom.set_ylabel("true Z")
bottom.set_xlabel("mass")
plt.show()
```

`true_z` should have a peak where the signal was injected. If `mu = 0` there is no signal,
and `true_z` just follows the random fluctuations.

### Output files

`output/functions/`: `background.npy`, `bin_edges.npy`, `names.npy`

`output/generated/`:

| File | Contents |
|---|---|
| `bin_content.npy` | pseudo-data: integer event counts per bin |
| `true_z.npy` | significance of a bump at each bin (the training target) |
| `background.npy` | the smooth background the data were drawn from |
| `signal_shape.npy` | shape of the injected signal, normalised to 1 (multiply by mu to get events) |
| `wanted_z_and_mu.npy` | `[wanted Z, mu]` per histogram; mu = 0 means no signal |
| `bin_edges.npy` | bin edges (one more entry than the number of bins) |
| `names.npy` | which background function and parameters each histogram came from |

## 5. Things to try

Change `config.yaml`, rerun, and see what changes:

- `percent_with_signal`: fraction of histograms that get a signal (0 = background only)
- `z_range`: how strong the injected signals are
- `injected_signal`: swap `gaussian` for `crystal_ball` (example in the config) or `voigt`
- `background_functions`: use only some of the shapes, or add your own to `functions.py`.
  A new function `myfunc(x, p0, p1)` also needs a `myfunc_params(x1, y1, x2, y2)` that
  returns `p0, p1` for a curve going from `(x1, y1)` down to `(x2, y2)`.
- `ranges`: number of bins, x range, and how many events the histograms have

The same `seed` always gives the same output. Change it to get a new random sample.

## How the code is organised

| File | What it does |
|---|---|
| `config.yaml` | all settings, with comments |
| `sample_functions.py` | step 1: random backgrounds from analytic functions |
| `generate.py` | step 2: signal injection, Poisson fluctuation, Z-scan |
| `workspace.py` | statistics for one histogram: signal shapes, Poisson likelihood fit, significance |
| `functions.py` | the background functions |
| `signals.py` | the signal shapes (gaussian, crystal_ball, voigt) |

### How the significance is computed

For a signal hypothesis at bin *j*, the code fits the signal strength mû to the data by
maximising the Poisson likelihood of background + mu × signal. It compares this with the
background-only fit (mu = 0):

    q0 = 2 × [ NLL(mu=0) − NLL(mu=mû) ],   Z = ±√q0

Z is negative when mû < 0, which means a deficit instead of an excess. In `generate.py`,
the injected signal strength is chosen so that the noise-free (Asimov) histogram has
exactly the wanted Z. After the Poisson fluctuation, the actual Z at the signal position
will be close to the wanted Z, but not exactly equal to it.
