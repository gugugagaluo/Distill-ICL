from math import sqrt, log
from statistics import mean, pstdev
from model import ask, predict


def reward(scores, penalty=1):
    return mean(scores) - penalty * pstdev(scores)


def propose(*args):
    for attempt in range(4):
        try:
            obj = ask(*args)
            if (
                isinstance(obj.get("candidate_actions"), list)
                and len(obj["candidate_actions"]) == 3
            ):
                return obj
        except ValueError:
            pass
    raise ValueError("Missing proposals")


def unused(prefix, actions):
    seen = {" ".join(x.split()) for x in prefix}
    fresh = []
    for x in actions:
        key = " ".join(x.split())
        if key and key not in seen:
            seen.add(key)
            fresh.append(x)
    return fresh


def search(task, ds, budget, pool):
    tree = {(): dict(n=0, q=0)}
    pending = {}
    children = {(): []}
    trace = []

    def expand(s):
        return propose(
            """Propose exactly three diverse reusable visual or semantic checks for the next action after the prefix. Target the hardest visual distinctions among the options. Each check should apply to every class. Use the demonstration to propose a test, never its outcome. Return candidate_actions, an array of three objects with action_text, visual_check, why_next, merge_hint.""",
            dict(task=task, prefix=v),
            [s],
            True,
        )["candidate_actions"]

    for _ in range(budget):
        v = ()
        while v in pending and not pending[v]:
            v = max(
                children[v],
                key=lambda w: tree[w]["q"]
                + sqrt(log(tree[v]["n"] + 1) / (tree[w]["n"] + 1)),
            )
        if v not in pending:
            for attempt in range(3):
                proposed = list(pool.map(expand, ds))
                if any(len(p) != 3 for p in proposed):
                    raise ValueError("Expected three actions per ICD")
                actions = ask(
                    """Merge semantically equivalent next checks across demonstrations. Keep distinct checks, exclude repeats of prefix steps. Return actions, a nonempty array of concise transferable action strings without answers, in first occurrence order.""",
                    dict(task=task, prefix=v, proposals=proposed),
                )["actions"]
                if not actions or not all(
                    isinstance(a, str) and a.strip() for a in actions
                ):
                    raise ValueError(actions)
                pending[v] = unused(v, actions)
                if pending[v]:
                    break
            else:
                raise ValueError("No transferable action after three attempts")
        u = v + (pending[v].pop(0),)
        children[v].append(u)
        children[u] = []
        tree[u] = dict(n=0, q=0)
        predictions = list(pool.map(lambda s: predict(s, u), ds))
        scores = [int(r["letter"] == s["answer"]) for r, s in zip(predictions, ds)]
        value = reward(scores)
        for i in range(len(u) + 1):
            node = tree[u[:i]]
            node["n"] += 1
            node["q"] += (value - node["q"]) / node["n"]
        trace.append(
            dict(
                prefix=u,
                remaining=list(pending[v]),
                scores=scores,
                reward=value,
                letters=[p["letter"] for p in predictions],
            )
        )

    def score(v):
        return mean(tree[v[:i]]["q"] for i in range(1, len(v) + 1))

    best = max((v for v in tree if not children[v]), key=score)
    return best, trace
