"""Small teaching example. Re-solve from scratch for every exclusion."""
import argparse
import json
from pathlib import Path


def plan(records, budget):
    if type(budget) is not int or budget < 1 or len(records) > 20:
        raise ValueError("Use a positive integer budget and at most 20 example clips.")
    groups = {}
    by_id = {}
    for r in records:
        clip, source = r["clip"], r["source"]
        if (not isinstance(clip, str) or not isinstance(source, str)
                or clip in by_id or type(r["ms"]) is not int or r["ms"] < 1
                or type(r["score"]) is not int or not 0 <= r["score"] <= 10**9):
            raise ValueError("Invalid example record.")
        by_id[clip] = r
        groups.setdefault(source, []).append(clip)
    if len(groups) > 5:
        raise ValueError("This demonstration accepts at most five sources.")

    def solve(excluded=None):
        # Keep one best playlist per exact duration after each source.
        choices = {0: (0, ())}
        for group in groups.values():
            updated = choices.copy()
            for clip in group:
                if clip == excluded:
                    continue
                for used, (score, ids) in choices.items():
                    duration = used + by_id[clip]["ms"]
                    total = score + by_id[clip]["score"]
                    if duration <= budget and total > updated.get(duration, (-1, ()))[0]:
                        updated[duration] = (total, ids + (clip,))
            choices = updated
        used = max(choices, key=lambda ms: (choices[ms][0], -ms))
        value, clips = choices[used]
        return value, used, clips

    best, used, clips = solve()
    playlist = []
    for clip in clips:
        alternative = solve(clip)[0]
        playlist.append({"clip": clip, "exclusion_cost": (best - alternative) / 1e9})
    return {"objective": best / 1e9, "used_ms": used, "playlist": playlist}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget-ms", type=int, required=True)
    args = parser.parse_args()
    result = plan(json.loads(args.input.read_text(encoding="utf-8-sig")), args.budget_ms)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
