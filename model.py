import base64, json, re
from functools import lru_cache
from client import complete


@lru_cache(None)
def image(path):
    mime = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg"}[path.suffix.lower()]
    return (
        "data:image/" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()
    )


def ask(instruction, data, samples=(), sample=False):
    content = [
        dict(
            type="text",
            text=instruction
            + " Return JSON only. Keep text brief.\n"
            + json.dumps(data),
        )
    ]
    for s in samples:
        fields = {k: s[k] for k in ("id", "question", "options", "gold") if k in s}
        fields["role"] = "demonstration" if "gold" in fields else "target"
        content.extend(
            [
                dict(type="text", text=json.dumps(fields)),
                dict(type="image_url", image_url=dict(url=image(s["path"]))),
            ]
        )
    if samples and "gold" not in samples[-1]:
        target = samples[-1]
        content.append(
            dict(
                type="text",
                text="Answer only the TARGET question: "
                + target["question"]
                + " Choose only from these TARGET options: "
                + json.dumps(target["options"]),
            )
        )
    return complete([dict(role="user", content=content)], sample)


def blind(s):
    return {k: s[k] for k in ("id", "question", "options", "path")}


def predict(target, chain=(), support=(), experiences=(), sample=False):
    prompt = """Answer the last image's question from its own visual evidence. Earlier labeled examples are demonstrations. Never copy support answers or use their frequencies.
Return JSON with target_evidence, final_answer (letter and text), answer_tag (exactly <answer>LETTER</answer>, replacing LETTER by one option letter)."""
    if chain:
        prompt += """ Follow the ordered chain. Include observations (array of exactly one short visual finding string per step, in order, no option letters), and experience_usage (briefly explain used or ignored cues). Check each cue only at its step and only when visually supported by the target."""
    if chain:
        prompt += " Start with observations. Report each step as a short, concrete visual finding, including uncertainty. Compare the strongest alternative using visible differences before choosing. Use no option letters in findings."
    if sample:
        prompt += f" Required observations length: {len(chain)}. Each entry must be a nonempty string."
    for _ in range(6):
        try:
            out = ask(
                prompt,
                dict(chain=chain, experiences=experiences),
                [*support, blind(target)],
                sample,
            )
            match = re.fullmatch(
                r"<answer>([A-Z])</answer>", str(out.get("answer_tag", "")).strip()
            )
            obs = out.get("observations", [])
            if (
                match
                and match[1] in target["options"]
                and (
                    not sample
                    or (
                        isinstance(obs, list)
                        and len(obs) == len(chain)
                        and all(isinstance(x, str) and x.strip() for x in obs)
                    )
                )
            ):
                return dict(letter=match[1], output=out)
        except json.JSONDecodeError:
            continue
    return dict(letter=None, output={})
