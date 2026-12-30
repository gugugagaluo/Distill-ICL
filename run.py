import argparse, hashlib, json
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from model import blind
from client import MODEL, meter, set_limit
from search import search
from experience import distill
from inference import infer


def prepare(path, budget, n):
    episode = json.loads(path.read_text())
    task, support, queries = (episode[k] for k in ("task", "support", "queries"))
    if not queries or len(support) < 2 or min(n, budget) < 1:
        raise ValueError("Invalid episode or budget")
    seen = set()
    pairs = set()
    for i, row in enumerate(support + queries):
        opts = row["options"]
        if (
            not isinstance(opts, dict)
            or len(opts) < 2
            or any(len(k) != 1 or not "A" <= k <= "Z" for k in opts)
        ):
            raise ValueError("Use distinct single uppercase option letters")
        if (i < len(support) or "answer" in row) and row.get("answer") not in opts:
            raise ValueError("Answer does not map to an option")
        image = path.parent / row["image"]
        if image.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            raise ValueError("Use PNG or JPEG files")
        with Image.open(image) as im:
            h = (im.size, hashlib.sha256(im.convert("RGB").tobytes()).digest())
        question = " ".join(row["question"].split())
        if not question or (h, question) in pairs:
            raise ValueError("Empty question or duplicate image-question pair")
        if i >= len(support) and h in seen:
            raise ValueError("Repeated query image or overlap with support")
        pairs.add((h, question))
        seen.add(h)
        row.update(id=f"image_{i}", path=image)
        if i < len(support):
            row["gold"] = row["options"][row["answer"]]
    if len({"class_id" in s for s in support}) > 1:
        raise ValueError("Incomplete class IDs")
    return task, support, queries


def preflight(path, budget=50, n=20):
    task, ds, qs = prepare(path, budget, n)
    m = len(ds)
    return dict(
        model=MODEL,
        task=task,
        support=m,
        queries=len(qs),
        S=budget,
        N=n,
        minimum_calls=m * (budget + n) + m + 1 + 2 * len(qs),
    )


def evaluate(path, budget=50, n=20):
    task, support, queries = prepare(path, budget, n)
    with ThreadPoolExecutor(3) as pool:
        chain, trace = search(task, support, budget, pool)
        cues, stats, runs = distill(task, support, chain, n, pool)

        def pair(q):
            x = blind(q)
            return dict(
                base=infer(task, support, x, [], []),
                full=infer(task, support, x, chain, cues),
            )

        answers = list(pool.map(pair, queries))
    result = dict(
        model=MODEL,
        usage=meter(),
        S=budget,
        N=n,
        chain=chain,
        cues=cues,
        trace=trace,
        stats=stats,
        rollouts=runs,
        answers=answers,
    )
    if all("answer" in q for q in queries):
        result["correct"] = {
            arm: sum(a[arm]["letter"] == q["answer"] for a, q in zip(answers, queries))
            for arm in ("base", "full")
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episode", type=Path)
    p.add_argument("--search", type=int, default=50)
    p.add_argument("--rollouts", type=int, default=20)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Check input and print a lower bound on calls, without network access",
    )
    p.add_argument(
        "--max-calls",
        type=int,
        help="Hard cap on HTTP attempts, including malformed-output retries",
    )
    args = p.parse_args()
    plan = preflight(args.episode, args.search, args.rollouts)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False))
        raise SystemExit()
    if args.max_calls is not None and args.max_calls < plan["minimum_calls"]:
        p.error(f"At least {plan['minimum_calls']} requests needed; no calls made")
    set_limit(args.max_calls)
    path = args.episode
    target = path.with_suffix(f".S{args.search}.N{args.rollouts}.result.json")
    if target.exists():
        p.error(f"Output already exists: {target}")
    try:
        result = evaluate(path, args.search, args.rollouts)
    finally:
        print(json.dumps(meter()))
    with target.open("x") as f:
        json.dump(result, f, indent=2)
    print(target, result.get("correct"))
