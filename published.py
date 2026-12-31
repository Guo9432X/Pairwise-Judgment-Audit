"""Descriptive reanalysis of rounded columns from Brocai & Becker, Table 1."""

import csv
from pathlib import Path
from scipy.stats import spearmanr

folder = Path(__file__).resolve().parent / "evidence"


def correlation(data, key):
    return spearmanr(
        [float(x[key]) for x in data], [float(x["ranking"]) for x in data]
    ).statistic


def comparisons(rows):
    judges = list(dict.fromkeys(r["judge"] for r in rows))
    assert len(judges) == 6 and len(rows) == 12
    for corpus in ["pooled", "CLEAR", "ASAP"]:
        subset = [r for r in rows if corpus == "pooled" or r["corpus"] == corpus]
        for excluded in ["none", *judges]:
            sample = [r for r in subset if r["judge"] != excluded]
            yield [
                corpus,
                excluded,
                len(sample),
                *(correlation(sample, k) for k in ("overall", "close", "far")),
            ]


if __name__ == "__main__":
    with (folder / "published.csv").open() as stream:
        results = list(comparisons(list(csv.DictReader(stream))))
    with (folder / "subgroups.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["corpus", "excluded", "n", "overall", "close", "far"])
        writer.writerows(results)
    for row in results[::7]:
        print(row)
    gaps = [r[-1] - r[-3] for r in results[1:7]]
    print("Pooled leave-one-judge-out gap range", min(gaps), max(gaps))
