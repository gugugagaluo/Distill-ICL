from model import ask

PROMPT = """Summarize visual attributes explaining reliable execution at the supplied critical node only. For pivotal, contrast the two sets of successful observations. For fragile, identify the attribute shared by successful observations but missed or misread in failures. Ground each attribute in its demonstration image. Do not infer new facts or propagate a demonstration answer as a general rule. Return JSON with attributes (object mapping each supplied image ID to a short visual attribute string), guidance (one short step-local cue), category (the applicable question category), option_schema (the semantic type of choices for which the cue is useful). Avoid option letters."""


def summarize(task, chain, stat, support):
    k = stat["node"]
    assert chain[k - 1] == stat["action"]
    ids = stat["images"]
    ds = [next(x for x in support if x["id"] == key) for key in ids]
    dictionary = {int(k): v for k, v in stat["dictionary"].items()}
    evidence = []
    for i, group in enumerate(stat["groups"]):
        evidence.append(
            dict(
                image=ids[min(i, len(ids) - 1)],
                success=i == 0 or len(ids) > 1,
                conclusions=[dictionary[x] for x in group],
            )
        )
    node = dict(index=k, action=chain[k - 1], js=stat["js"], counts=stat["counts"])
    payload = dict(
        task=task,
        format="multiple choice",
        experience_type=stat["kind"],
        chain=chain,
        selected=node,
        evidence=evidence,
    )
    obj = ask(PROMPT, payload, ds)
    attrs = obj["attributes"]
    if set(attrs) != set(ids) or not all(
        isinstance(s, str) and s.strip()
        for s in [
            *attrs.values(),
            obj["guidance"],
            obj["category"],
            obj["option_schema"],
        ]
    ):
        raise ValueError("Missing or misaligned experience fields")
    return dict(
        kind=stat["kind"],
        selected_node=node,
        attributes=[
            dict(image_id=x["id"], attribute=attrs[x["id"]], answer_text=x["gold"])
            for x in ds
        ],
        guidance=obj["guidance"],
        scope=dict(
            task=task, category=obj["category"], option_schema=obj["option_schema"]
        ),
    )
