"""Rebuild the eight choices and the 200 ranks used in the worked example."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from simulation.btsim.bt import build_wins_matrix, fit_bt_mm
from simulation.btsim.population import draw_beta, pick_flips

DIR = Path(__file__).resolve().parent / "evidence"
RUN = 91


def write(name, header, rows):
    with (DIR / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    g = np.random.default_rng([0, RUN])
    beta = draw_beta(g, "normal", 200)
    a, b = np.triu_indices(200, 1)
    idx = g.choice(len(a), 4000, replace=False)
    i, j = a[idx], b[idx]
    delta = beta[i] - beta[j]
    p = 1 / (1 + np.exp(-delta))
    reader = (g.random(len(p)) < p).astype(np.int8)
    second = (np.random.default_rng([71, RUN]).random(len(p)) < p).astype(np.int8)

    def ranks(labels):
        return rankdata(-fit_bt_mm(build_wins_matrix(200, i, j, labels)))

    ref = [ranks(reader), ranks(second), rankdata(-beta)]
    with (DIR / "paired.csv").open() as stream:
        paired = {
            (row["arm"], float(row["q"])): row
            for row in csv.DictReader(stream)
            if int(row["run"]) == RUN
        }
    decisions, positions = {}, {}
    for arm, size in [("flip", 1600), ("coin", 3200)]:
        for q in (0.10, 0.85):
            draw = np.random.default_rng([0, RUN, round(q * 1000)])
            z = pick_flips(draw, abs(delta), size, q, 3.0)
            y = reader.copy()
            y[z] = (1 - y[z]) if arm == "flip" else draw.integers(0, 2, size=size)
            decisions[arm, q] = y
            pos = ranks(y)
            positions[arm, q] = pos
            target = paired[arm, q]
            for key, other in zip(("human", "independent", "latent"), ref):
                assert abs(spearmanr(pos, other).statistic - float(target[key])) < 1e-10
            hits = np.count_nonzero((pos <= 20) & (ref[2] <= 20))
            assert hits == round(20 * float(target["top20"]))
            assert abs((reader == y).mean() - float(target["agreement"])) < 1e-10
            print(arm, q, "hits", hits, "agreement", (reader == y).mean())
    write(
        "case_pairs.csv",
        ["pair", "left_id", "right_id", "reader", "flip", "coin"],
        zip(
            range(1, 9),
            i[:8],
            j[:8],
            reader[:8],
            decisions["flip", 0.1][:8],
            decisions["coin", 0.1][:8],
        ),
    )
    write(
        "case_ranks.csv",
        ["item_id", "original", "redrawn", "latent", "low_q", "high_q"],
        zip(range(200), *ref, positions["flip", 0.1], positions["flip", 0.85]),
    )


if __name__ == "__main__":
    main()
