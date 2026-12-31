"""ReplayMSA: aggregate audit and a synthetic, label-free optimization test."""

from itertools import product
import json
from pathlib import Path
import random
from planner import plan


def classify(direct, reversed_aligned, same):
    """Inputs are signed marginal differences in the same clip coordinates."""
    sign = direct * reversed_aligned
    key = "翻转" if sign < 0 else "同向" if sign > 0 else "至少一次平局"
    return key + ("_同标签" if same else "_异标签")


def count_flips():
    counts = json.loads(
        Path(__file__).with_name("counts.json").read_text(encoding="utf-8-sig")
    )
    for arm, row in counts.items():
        sizes = [
            sum(v for k, v in row.items() if k.endswith(label))
            for label in ["同标签", "异标签"]
        ]
        assert sizes == [116, 51]
        a, b = row["翻转_同标签"], row["翻转_异标签"]
        print(arm, "flips", a + b, "share same", a / (a + b), "rates", a / 116, b / 51)
    assert classify(0, -1, True) == "至少一次平局_同标签"
    assert classify(0.2, -0.1, False) == "翻转_异标签"


def item(source, clip, seconds, percent):
    return dict(source=source, clip=clip, ms=1000 * seconds, score=percent * 10**7)


def example():
    # Synthetic. The two scores of A swap. The labels are used only after planning.
    truth = {"short": 1, "long": 1, "other": 1}
    for limit in (10, 12):
        for s, l in [(90, 55), (55, 90)]:
            rows = [
                item("A", "short", 4, s),
                item("A", "long", 6, l),
                item("B", "other", 6, 30),
            ]
            result = plan(rows, 1000 * limit)
            clips = [x["clip"] for x in result["playlist"]]
            hits = sum(truth[c] for c in clips)
            print(limit, clips, result["objective"], hits)
            assert hits == (1 if limit == 10 and s == 55 else 2)


def exhaustive():
    """Small random instances; compare every selected exclusion against enumeration."""
    rng = random.Random(73)
    for _ in range(500):
        groups = [
            [
                item(str(i), f"{i}-{j}", rng.randint(1, 8), rng.randint(0, 10))
                for j in range(rng.randint(1, 3))
            ]
            for i in range(rng.randint(1, 5))
        ]
        budget = 1000 * rng.randint(1, 18)
        options = []
        for combo in product(*[[None, *g] for g in groups]):
            path = [x for x in combo if x]
            if sum(x["ms"] for x in path) <= budget:
                options.append(
                    (sum(x["score"] for x in path), {x["clip"] for x in path})
                )
        opt = max(v for v, _ in options)
        r = plan(sum(groups, []), budget)
        assert round(1e9 * r["objective"]) == opt
        for x in r["playlist"]:
            alt = max(v for v, chosen in options if x["clip"] not in chosen)
            assert round(1e9 * x["exclusion_cost"]) == opt - alt
    print("Exhaustive verification passed: 500 instances")


if __name__ == "__main__":
    count_flips()
    example()
    exhaustive()
