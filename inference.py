from model import image, blind
from client import complete
import json, re


def messages(task, ds, target, chain, cues):
    guided = bool(chain)
    system = "You are a multimodal reasoning assistant at test time. "
    if guided:
        system += "Answer the target question by combining three sources of context: few-shot ICDs, the normative reasoning chain, and chain-local experiences. Follow the normative chain step by step. Use experiences only as localized cues, contrasts, or warnings for executing the corresponding chain steps. The final answer must be grounded in the target image and target options, not copied from support labels or experience examples."
    else:
        system += "Answer the target question using few-shot in-context demonstrations and the target sample. The final answer must be grounded in the target image and target options, not copied from support labels."
    content = []

    def text(s):
        content.append(dict(type="text", text=s))

    def show(x):
        text("Image: " + x["id"])
        content.append(dict(type="image_url", image_url=dict(url=image(x["path"]))))
        text("Question: " + x["question"] + "\nOptions: " + json.dumps(x["options"]))

    text(
        "Answer the target query using the provided context.\n<Task Description>\nTask type: "
        + task
        + "\nAnswer format: one option letter and text\nOption schema: "
        + ", ".join(target["options"])
        + "\n</Task Description>\n<In-Context Demonstrations>"
    )
    for x in ds:
        show(x)
        text("Answer: " + x["answer"] + " " + x["gold"])
    text("</In-Context Demonstrations>")
    if guided:
        text(
            "<Normative Chain>\n"
            + json.dumps(chain)
            + "\n</Normative Chain>\n<Chain-Local Experiences>\n"
            + json.dumps(cues)
            + "\n</Chain-Local Experiences>"
        )
    text("<Target Sample>")
    show(target)
    text("</Target Sample>")
    if guided:
        text(
            "Follow the normative chain step by step. At each node, inspect the target image, write the target-image observation for that node, and then check whether any chain-local experience gives a relevant cue or warning. Apply an experience only when its visual condition is actually observed in the target image."
        )
    text(
        "Do not use support-image labels, answer frequency, or rollout success labels as evidence for the target."
    )
    text(
        "Return only a JSON object with these keys:\n"
        + (
            "chain_observations: one target-image observation for each node.\nexperience_usage: experiences used or ignored, with a short reason.\n"
            if guided
            else ""
        )
        + "target_evidence: decisive evidence from the target image only.\nfinal_answer: one option letter and answer text.\nanswer_tag: <answer>LETTER</answer>."
    )
    return [dict(role="system", content=system), dict(role="user", content=content)]


def infer(task, ds, q, chain, cues):
    msg = messages(task, ds, blind(q), chain, cues)
    for _ in range(6):
        try:
            out = complete(msg)
        except json.JSONDecodeError:
            continue
        m = re.fullmatch(
            r"<answer>([A-Z])</answer>", str(out.get("answer_tag", "")).strip()
        )
        if m and m[1] in q["options"]:
            return dict(letter=m[1], output=out)
    return dict(letter=None, output={})
