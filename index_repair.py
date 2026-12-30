def rebuild(obj, findings):
    if set(obj) != {"categories", "assignments"}:
        raise ValueError("schema")
    cats = obj["categories"]
    groups = {i: [] for i in range(1, len(cats) + 1)}
    labels = {}
    for a in obj["assignments"]:
        k = a["rollout_id"]
        i = a["label"]
        if (
            type(k) is not int
            or type(i) is not int
            or k in labels
            or i not in groups
            or k not in findings
        ):
            raise ValueError("assignment")
        if a["textual"] != cats[i - 1]["textual"]:
            raise ValueError("text conflict")
        labels[k] = i
        groups[i].append(k)
    if set(labels) != set(findings):
        raise ValueError("missing assignment")
    tagged = set()
    for i, c in enumerate(cats, 1):
        if not isinstance(c["member_ids"], list):
            raise ValueError("membership")
        for k in c["member_ids"]:
            if type(k) is not int or k in tagged or labels.get(k) != i:
                raise ValueError("conflicting membership")
            tagged.add(k)
    if tagged == set(findings):
        raise ValueError("no missing links")
    return dict(
        categories=[dict(c, member_ids=groups[i]) for i, c in enumerate(cats, 1)],
        assignments=obj["assignments"],
    )
