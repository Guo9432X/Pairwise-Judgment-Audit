"""Paired mechanism and reference checks, reusing the upstream BT implementation."""

import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import spearmanr, t
from simulation.btsim.population import pick_flips, draw_beta
from simulation.btsim.bt import fit_bt_mm, build_wins_matrix

OUT = Path(__file__).resolve().parent / "evidence"
I, J = np.triu_indices(200, 1)
METRICS = ("human", "latent", "independent", "top20", "agreement")


def replicate(run):
    rng = np.random.default_rng([0, run])
    beta = draw_beta(rng, "normal", 200)
    ids = rng.choice(len(I), 4000, replace=False)
    i, j = I[ids], J[ids]
    d = beta[i] - beta[j]
    p = 1 / (1 + np.exp(-d))
    human = (rng.random(len(d)) < p).astype(np.int8)

    def fit(y):
        return fit_bt_mm(build_wins_matrix(200, i, j, y))

    reference = fit(human)
    # Same graph and strengths, new label noise. No labels shared with judges.
    other = fit((np.random.default_rng([71, run]).random(len(d)) < p).astype(np.int8))
    truth20 = set(np.argsort(beta)[-20:])
    rows = []
    for arm, size in [("flip", 1600), ("coin", 3200)]:
        for q in (0.10, 0.85):
            g = np.random.default_rng([0, run, round(1000 * q)])
            z = pick_flips(g, abs(d), size, q, 3.0)
            y = human.copy()
            y[z] = 1 - y[z] if arm == "flip" else g.integers(0, 2, size=size)
            fitted = fit(y)
            rho = [spearmanr(fitted, ref).statistic for ref in (reference, beta, other)]
            recall = len(truth20.intersection(np.argsort(fitted)[-20:])) / 20
            rows.append([run, arm, q, *rho, recall, np.mean(y == human)])
    return rows


def write(name, header, data):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [a for block in pool.map(replicate, range(200)) for a in block]
    write("paired.csv", ["run", "arm", "q", *METRICS], rows)
    with (OUT / "reference.csv").open(encoding="utf-8-sig") as f:
        ref = list(csv.reader(f))[1:]
    summary = []
    for index, arm in enumerate(["flip", "coin"]):
        arr = np.array([r[3:] for r in rows if r[1] == arm]).reshape(200, 2, -1)
        assert np.allclose(
            arr.mean(0)[:, 0],
            [float(ref[6 * index + k][4]) for k in (0, 5)],
            atol=1e-10,
            rtol=0,
        )
        for k, measure in enumerate(METRICS):
            diff = arr[:, 0, k] - arr[:, 1, k]
            half = t.ppf(0.975, 199) * diff.std(ddof=1) / np.sqrt(200)
            summary.append(
                [
                    arm,
                    measure,
                    *arr.mean(0)[:, k],
                    diff.mean(),
                    diff.mean() - half,
                    diff.mean() + half,
                    (diff > 0).sum(),
                    (diff == 0).sum(),
                ]
            )
    write(
        "contrasts.csv",
        ["arm", "metric", "low", "high", "delta", "lower", "upper", "wins", "ties"],
        summary,
    )
    for row in summary:
        print(row[0], row[1], *(round(float(v), 5) for v in row[2:]))
