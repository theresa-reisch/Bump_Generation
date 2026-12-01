"""Step 1: sample smoothly falling background histograms from analytic functions.

For every function in the config, draw random x range, y range and number of bins,
fix the function parameters so the curve goes from y_max at the first bin to y_min
at the last, and save the bin contents and bin edges.

Usage: python sample_functions.py --config config.yaml
"""
import argparse
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

import functions


def evaluate(func, x, y_max, y_min, n=None):
    """Evaluate background function `func` at x, from y_max at x[0] down to y_min at x[-1]."""
    f = getattr(functions, func)
    f_params = getattr(functions, func + "_params")
    x1, x2 = x[0], x[-1]

    if func == "one_over_x_to_nth":
        p0, p1 = f_params(x1, y_max, x2, y_min, n)
        return f(x, p0, p1, n), (p0, p1, n)

    p0, p1 = f_params(x1, y_max, x2, y_min)
    if func == "parabola_half":
        y = f(x, p0, p1, x2, y_min)
    elif func == "cos_quarter":
        y = f(x, p0, p1, y_max, y_min)
    elif func == "cosh_half":
        y = f(x, p0, p1, x2)
    else:
        y = f(x, p0, p1)
    return y, (p0, p1)


def rescale_minimum(y, x, target):
    """Bend the curve exponentially so its minimum becomes `target` while its maximum stays put."""
    y_min = max(np.min(y), target)
    i_min, i_max = np.argmin(y), np.argmax(y)
    return y * np.exp(np.log(target / y_min) * (x - x[i_max]) / (x[i_min] - x[i_max]))


def format_name(func, params, digits):
    return "_".join([func] + [f'{float(f"{p:.{digits}g}"):g}' for p in params])


def sample_functions(config):
    rng = np.random.default_rng(config["seed"])
    funcs = config["background_functions"]
    r = config["ranges"]
    n_per_func = int(np.ceil(config["number_of_samples"] / len(funcs)))
    n_total = len(funcs) * n_per_func

    # Exponent of one_over_x_to_nth
    if "one_over_x_to_nth" in funcs:
        rnd_n = rng.uniform(0.01, 10, size=n_per_func).astype("longdouble")

    # y range: draw (y_min, y_max) pairs, redraw until y_min < y_max
    y_mins = rng.uniform(*r["y_min"], size=n_total).astype("longdouble")
    y_maxs = rng.uniform(*r["y_max"], size=n_total).astype("longdouble")
    ok = y_mins < y_maxs
    y_mins, y_maxs = y_mins[ok], y_maxs[ok]
    while len(y_mins) < n_total:
        missing = n_total - len(y_mins)
        y_mins = np.concatenate((y_mins, rng.uniform(*r["y_min"], size=missing).astype("longdouble")))
        y_maxs = np.concatenate((y_maxs, rng.uniform(*r["y_max"], size=missing).astype("longdouble")))
        ok = y_mins < y_maxs
        y_mins, y_maxs = y_mins[ok], y_maxs[ok]
    y_mins = y_mins.reshape(len(funcs), n_per_func)
    y_maxs = y_maxs.reshape(len(funcs), n_per_func)

    # x range: two sorted uniform draws in [x_min, x_max]
    x_pairs = rng.uniform(r["x"][0], r["x"][1], size=(len(funcs), n_per_func, 2)).astype("longdouble")
    x_pairs.sort(axis=-1)

    names, backgrounds, bin_edges = [], [], []
    seen = set()
    for i, func in enumerate(funcs):
        print(f"Generating backgrounds for {func}")
        for j in tqdm(range(n_per_func)):
            nbins = rng.integers(low=r["nbins"][0], high=r["nbins"][1])
            edges = np.linspace(x_pairs[i, j, 0], x_pairs[i, j, 1], num=nbins + 1)
            centers = (edges[1:] + edges[:-1]) / 2

            n = rnd_n[j] if func == "one_over_x_to_nth" else None
            y, params = evaluate(func, centers, y_maxs[i, j], y_mins[i, j], n)
            y = np.asarray(y, dtype=float)
            if not np.isfinite(y).any():
                print(f"{func} too big: skipping")
                continue

            if config["rescale_minimum"] != 0:
                y = rescale_minimum(y, centers, config["rescale_minimum"])

            # Name from the parameters, with enough significant digits to be unique
            digits = 2
            while format_name(func, params, digits) in seen and digits < 10:
                digits += 1
            name = format_name(func, params, digits)
            seen.add(name)

            names.append([name])
            backgrounds.append(np.asarray(y, dtype=float))
            bin_edges.append(np.asarray(edges, dtype=float))

    save(config["output_dir"], config, names=np.array(names, dtype=object), background=backgrounds, bin_edges=bin_edges)


def save(output_dir, config, **arrays):
    """Save each list as an .npy object array (one entry per histogram) plus a copy of the config."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{output_dir}/config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    for label, rows in arrays.items():
        if isinstance(rows, np.ndarray):
            out = rows
        else:  # variable-length rows -> 1D object array
            out = np.empty(len(rows), dtype=object)
            for k, row in enumerate(rows):
                out[k] = row
        np.save(f"{output_dir}/{label}.npy", out)
        print(f"> Saved {len(rows)} entries to {output_dir}/{label}.npy")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, help="overrides functions.seed")
    parser.add_argument("--output_dir", help="overrides functions.output_dir")
    parser.add_argument("--number_of_samples", type=int, help="overrides functions.number_of_samples")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)["functions"]
    for key in ("seed", "output_dir", "number_of_samples"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)

    sample_functions(config)


if __name__ == "__main__":
    main()
