"""Check the twelve default points and the paired extension."""

from pathlib import Path
import csv
import json
import math
from statistics import mean, stdev

root = Path(__file__).resolve().parent


def read(name):
    with (root / "evidence" / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


reference = read("reference.csv")
paired = read("paired.csv")
assert len(reference) == 12 and len(paired) == 800
for figure, name in enumerate(("humancalib", "blindzone"), start=1):
    data = json.loads(
        (root / "simulation" / "results" / f"sim_{name}_settings.json").read_text()
    )
    cfg = data["config"]
    assert (
        cfg["n_items"],
        cfg["n_pairs"],
        cfg["n_runs"],
        cfg["seed"],
        cfg["gold"],
    ) == (200, 4000, 200, 0, "human")
    assert len(data["rows"]) == 6
    for row, ref in zip(data["rows"], reference[(figure - 1) * 6 : figure * 6]):
        values = [
            figure,
            row["share"],
            row["agr_human"],
            row["acc_gold"],
            row["rho"],
            row["rho_se"],
            row["dis_by_bucket"][0],
            row["dis_by_bucket"][-1],
        ]
        assert all(
            abs(x - float(y)) < 1e-10 for x, y in zip(values, ref.values(), strict=True)
        )
        assert (
            abs(
                sum(x * y for x, y in zip(row["bucket_share"], row["dis_by_bucket"]))
                + row["agr_human"]
                - 1
            )
            < 1e-10
        )
for contrast in read("contrasts.csv"):
    values = {
        (int(r["run"]), float(r["q"])): float(r[contrast["metric"]])
        for r in paired
        if r["arm"] == contrast["arm"]
    }
    diff = [values[i, 0.1] - values[i, 0.85] for i in range(200)]
    half = 1.97195654425 * stdev(diff) / math.sqrt(200)
    for key, target in [
        ("delta", mean(diff)),
        ("lower", mean(diff) - half),
        ("upper", mean(diff) + half),
    ]:
        assert abs(float(contrast[key]) - target) < 1e-10

    assert (
        abs(float(contrast["low"]) - mean(values[i, 0.1] for i in range(200))) < 1e-10
    )
    assert (
        abs(float(contrast["high"]) - mean(values[i, 0.85] for i in range(200))) < 1e-10
    )
    assert int(contrast["wins"]) == sum(x > 0 for x in diff)
    assert int(contrast["ties"]) == diff.count(0)

matched = read("matched.csv")
assert len(matched) == 400 and len(read("contrasts.csv")) == 10
coin = [r for r in paired if r["arm"] == "coin"]
for a, b in zip(matched, coin, strict=True):
    assert (a["run"], a["q"]) == (b["run"], b["q"])
    assert abs(float(a["coin"]) - float(b["human"])) < 1e-10
    assert int(a["initial_flips"]) == round(4000 * (1 - float(b["agreement"])))
diffs = {
    key: [
        float(lo[key]) - float(hi[key]) for lo, hi in zip(matched[::2], matched[1::2])
    ]
    for key in ["matched", "coin"]
}
diffs["change"] = [x - y for x, y in zip(diffs["matched"], diffs["coin"])]
summary = read("matched_summary.csv")
assert len(summary) == 2
for r in summary:
    diff = diffs[r["metric"]]
    half = 1.97195654425 * stdev(diff) / math.sqrt(200)
    for k, v in [
        ("delta", mean(diff)),
        ("lower", mean(diff) - half),
        ("upper", mean(diff) + half),
    ]:
        assert abs(float(r[k]) - v) < 1e-10
reanalysis = read("subgroups.csv")
assert len(reanalysis) == 21
for r, target in zip(
    reanalysis[::7],
    [(0.541, 0.245, 0.895), (0.371, 0.029, 0.812), (0.829, 0.829, 0.986)],
):
    assert tuple(round(float(r[k]), 3) for k in ["overall", "close", "far"]) == target
print(
    "Default simulations, paired differences, matched control and printed-table checks passed."
)


# Table 4 uses the three single-factor alternatives from the upstream CLI.
variants = {
    "oraclehuman": (
        "human",
        "deterministic",
        [0.891308423, 0.875776427, 0.854757594, 0.820265402, 0.778247761, 0.706816253],
    ),
    "uniform": (
        "population",
        "uniform",
        [0.825616508, 0.804963077, 0.773986140, 0.735608835, 0.668944274, 0.580281722],
    ),
    "agr80": (
        "disagree",
        0.2,
        [0.911735288, 0.910607410, 0.904063384, 0.900048324, 0.890551594, 0.883622831],
    ),
}
results = root / "simulation" / "results"
default = json.loads((results / "sim_humancalib_settings.json").read_text())["config"]
for tag, (key, value, targets) in variants.items():
    data = json.loads((results / f"sim_humancalib_settings_{tag}.json").read_text())
    assert data["config"] == {**default, key: value}
    for q, row, target in zip(default["shares"], data["rows"], targets, strict=True):
        assert q == row["share"]
        assert abs(row["rho"] - target) < 1e-8
        assert abs(row["agr_human"] - (1 - data["config"]["disagree"])) < 1e-10

ranks = read("case_ranks.csv")
assert len(ranks) == 200 and len(read("case_pairs.csv")) == 8
assert [
    int(float(ranks[84][k]))
    for k in ("original", "redrawn", "latent", "low_q", "high_q")
] == [16, 59, 20, 59, 20]
expected = {int(x["item_id"]) for x in ranks if float(x["latent"]) <= 20}
lo, hi = [
    {int(x["item_id"]) for x in ranks if float(x[k]) <= 20} & expected
    for k in ("low_q", "high_q")
]
assert (len(lo), len(hi), len(lo - hi), len(hi - lo)) == (9, 10, 3, 4)
print("All 18 additional simulation points and the top-20 example verified.")
