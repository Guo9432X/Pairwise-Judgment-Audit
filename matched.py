"""Control: random half of a fixed blind zone, exactly 1600 reversals.

The IID coins are coupled to a fixed count by adding/removing uniform indices
after drawing them. Conditional on the zone this yields a uniform subset.
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, t
from simulation.btsim.population import pick_flips
from simulation.btsim.bt import build_wins_matrix, fit_bt_mm


def run(index):
    g = np.random.default_rng([0, index])
    b = g.standard_normal(200)
    u, v = np.triu_indices(200, 1)
    sel = g.choice(len(u), 4000, replace=False)
    i, j = u[sel], v[sel]
    delta = b[i] - b[j]
    h = (g.random(4000) < 1 / (1 + np.exp(-delta))).astype(np.int8)

    def fit(y):
        return fit_bt_mm(build_wins_matrix(200, i, j, y))

    human = fit(h)
    result = []
    for code in (100, 850):
        jr = np.random.default_rng([0, index, code])
        z = pick_flips(jr, abs(delta), 3200, code / 1000, 3.0)
        y = h.copy()
        y[z] = jr.integers(0, 2, size=len(z))
        iid = spearmanr(human, fit(y)).statistic
        count = int((y != h).sum())
        adjust = np.random.default_rng([45, index, code])
        pool = z[(y[z] != h[z]) == (count > 1600)]
        change = adjust.choice(pool, abs(count - 1600), replace=False)
        y[change] = 1 - y[change]
        assert (y != h).sum() == 1600
        result.append(
            (index, code / 1000, count, iid, spearmanr(human, fit(y)).statistic)
        )
    return result


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "evidence"
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for block in pool.map(run, range(200)) for r in block]
    with (out / "matched.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(("run", "q", "initial_flips", "coin", "matched"))
        w.writerows(rows)
    with (out / "paired.csv").open() as f:
        coin = [float(x["human"]) for x in csv.DictReader(f) if x["arm"] == "coin"]
    assert np.allclose(coin, np.array(rows)[:, 3], rtol=0, atol=1e-10)
    data = np.array(rows).reshape(200, 2, 5)
    print("Means", data.mean(0))
    diff = data[:, 0, :] - data[:, 1, :]
    summary = []
    for name, values in [("matched", diff[:, 4]), ("change", diff[:, 4] - diff[:, 3])]:
        half = values.std(ddof=1) * t.ppf(0.975, 199) / np.sqrt(200)
        summary.append(
            [name, values.mean(), values.mean() - half, values.mean() + half]
        )
        print(*summary[-1])
    with (out / "matched_summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(("metric", "delta", "lower", "upper"))
        w.writerows(summary)
