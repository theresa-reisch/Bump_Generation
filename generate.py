"""Step 2: turn smooth backgrounds into pseudo-data with injected signals and their true Z-scan.

For every background histogram (repeated to reach number_of_samples):
  1. pick a signal position and a wanted significance Z,
  2. find the signal strength mu that gives that Z on the un-fluctuated background,
  3. Poisson-fluctuate background + mu * signal  -> bin_content (the "data"),
  4. scan a signal hypothesis over every bin and compute its Z  -> true_z (the training target).

Usage: python generate.py --config config.yaml
"""
import argparse
from multiprocessing import Pool

import numpy as np
import yaml
from tqdm import tqdm

from sample_functions import save
from workspace import Workspace


def load_backgrounds(input_paths):
    backgrounds, bin_edges, names = [], [], []
    for path in input_paths:
        b = np.load(f"{path}/background.npy", allow_pickle=True)
        e = np.load(f"{path}/bin_edges.npy", allow_pickle=True)
        n = np.load(f"{path}/names.npy", allow_pickle=True)
        print(f"Loaded {len(b)} backgrounds from {path}")
        backgrounds += [np.asarray(row, dtype=float) for row in b]
        bin_edges += [np.asarray(row, dtype=float) for row in e]
        names += [str(np.ravel(row)[0]) for row in n]
    # drop NaN bins
    backgrounds = [row[np.isfinite(row)] for row in backgrounds]
    bin_edges = [row[np.isfinite(row)] for row in bin_edges]
    return backgrounds, bin_edges, names


def inject_and_scan(job):
    """Build one pseudo-experiment. Returns None if a fit fails."""
    wksp, signal_bin, wanted_z, signal_offset = job

    # Injected signal: centred in `signal_bin`, shifted by a fraction of a bin width
    mean = wksp.bin_centers[signal_bin] + signal_offset * wksp.bin_widths[signal_bin]
    wksp.set_injected_signal(mean, signal_bin)
    wksp.set_hypothesis_signal(signal_bin)

    # Signal strength that gives the wanted significance (0 = background only)
    mu = wksp.mu_for_wanted_z(wanted_z) if wanted_z > 0 else 0.0
    if mu is None:
        return None
    wksp.mu = mu

    # Fluctuated pseudo-data and the Z-scan over all bins
    wksp.data = wksp.sample()
    z_scan = wksp.z_scan()
    if z_scan is None:
        return None
    return wksp.data, mu, z_scan, wksp.inj_sig_hist.copy()


def generate(config):
    rng = np.random.default_rng(config["seed"])

    backgrounds, bin_edges, names = load_backgrounds(config["input_paths"])
    print(f"Loaded total of {len(backgrounds)} background histograms")

    # Repeat each background so we get ~number_of_samples pseudo-experiments
    n_copies = max(1, int(np.round(config["number_of_samples"] / len(backgrounds))))
    backgrounds = [b for b in backgrounds for _ in range(n_copies)]
    bin_edges = [e for e in bin_edges for _ in range(n_copies)]
    names = [f"{n}_{k}" for n in names for k in range(1, n_copies + 1)]
    n_hists = len(backgrounds)
    print(f"Repeated each background {n_copies} times: {n_hists} histograms")

    # Random significance, whether there is a signal, and where it sits
    wanted_z = rng.uniform(*config["z_range"], size=n_hists)
    p = config["percent_with_signal"]
    has_signal = rng.choice([1, 0], size=n_hists, p=[p, 1 - p])
    lo, hi = config["edge"]
    signal_bin = [rng.choice(np.arange(int(lo * len(b)), int(hi * len(b))), size=1)[0] for b in backgrounds]
    if config.get("inject_at_bin_center", False):
        signal_offset = np.zeros(n_hists)
    else:
        signal_offset = [rng.uniform(-0.5, 0.5) for _ in range(n_hists)]

    # Independent seed for each histogram's Poisson fluctuation
    seeds = np.random.SeedSequence(config["seed"]).spawn(n_hists)

    jobs = [(Workspace(backgrounds[i], bin_edges[i], config["injected_signal"],
                       config["hypothesis_signal"], seed=seeds[i]),
             signal_bin[i], wanted_z[i] * has_signal[i], signal_offset[i])
            for i in range(n_hists)]

    with Pool(processes=config["pool"]) as pool:
        results = list(tqdm(pool.imap(inject_and_scan, jobs), total=n_hists, ncols=80))

    keep = [i for i, r in enumerate(results) if r is not None]
    print(f"Skipped {n_hists - len(keep)} histograms")

    save(config["output_dir"], config,
         bin_content=[results[i][0] for i in keep],                 # pseudo-data
         true_z=[results[i][2] for i in keep],                      # Z-scan target
         wanted_z_and_mu=np.array([[wanted_z[i], results[i][1]] for i in keep]),
         signal_shape=[results[i][3] for i in keep],                # normalised injected signal
         background=[backgrounds[i] for i in keep],                 # true (smooth) background
         bin_edges=[bin_edges[i] for i in keep],
         names=np.array([[names[i]] for i in keep], dtype=object))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, help="overrides generate.seed")
    parser.add_argument("--output_dir", help="overrides generate.output_dir")
    parser.add_argument("--input_paths", nargs="+", help="overrides generate.input_paths")
    parser.add_argument("--number_of_samples", type=int, help="overrides generate.number_of_samples")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)["generate"]
    for key in ("seed", "output_dir", "input_paths", "number_of_samples"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)

    generate(config)


if __name__ == "__main__":
    main()
