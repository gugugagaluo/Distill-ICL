from collections import Counter
from itertools import combinations
from math import log2
from model import predict
from abstraction import summarize


def js(a, b):
    p, q = Counter(a), Counter(b)
    total = 0
    for label in p.keys() | q.keys():
        x, y = p[label] / len(a), q[label] / len(b)
        mid = (x + y) / 2
        total += sum(t * log2(t / mid) / 2 for t in (x, y) if t)
    return total


from normalization import normalize


def distill(task, ds, chain, n, pool):
    runs = list(pool.map(lambda s: predict(s, chain, sample=True), ds * n))
    return extract(task, ds, chain, runs)


def extract(task, ds, chain, runs):

    keyed = ["class_id" in x for x in ds]
    if any(keyed) and not all(keyed):
        raise ValueError("Supply class_id on all support samples or none")
    classes = [x["class_id"] if all(keyed) else x["gold"] for x in ds]
    cues = []
    stats = []
    for k, action in enumerate(chain):
        findings = {
            j: r["output"]["observations"][k] for j, r in enumerate(runs) if r["letter"]
        }
        if not findings:
            continue
        labels = normalize(task, action, findings)
        groups = {(i, ok): [] for i in range(len(ds)) for ok in (True, False)}
        for j, row in labels.items():
            i = j % len(ds)
            groups[i, runs[j]["letter"] == ds[i]["answer"]].append(row["label"])
        pairs = [
            (i, j)
            for i, j in combinations(range(len(ds)), 2)
            if classes[i] != classes[j]
        ]
        for i, j in pairs + [(i, i) for i in range(len(ds))]:
            a, b = groups[i, True], groups[j, i != j]
            d = js(a, b) if a and b else None
            meta = dict(
                node=k + 1,
                action=action,
                kind="fragile" if i == j else "pivotal",
                images=[ds[t]["id"] for t in dict.fromkeys([i, j])],
                js=d,
                counts=[len(a), len(b)],
            )
            stats.append(
                dict(
                    **meta,
                    groups=[a, b],
                    dictionary={r["label"]: r["textual"] for r in labels.values()}
                )
            )
            if d is None or d <= (0.25 if i == j else 0.3):
                continue
            cues.append(summarize(task, chain, stats[-1], ds))
    return cues, stats, runs
