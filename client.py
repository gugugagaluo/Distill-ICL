import os, json, threading, requests

MODEL = os.getenv("MODEL", "").strip()
BASE = os.getenv("API_BASE", "").strip().rstrip("/")
_lock = threading.Lock()
_local = threading.local()
_limit = None
_count = 0
_tokens = 0
_reported = 0


def set_limit(n):
    global _limit, _count, _tokens, _reported
    if n is not None and n < 0:
        raise ValueError("Negative request cap")
    with _lock:
        _limit = n
        _count = _tokens = _reported = 0


def meter():
    with _lock:
        return dict(
            attempts=_count,
            reported_calls=_reported,
            reported_tokens=_tokens,
            cap=_limit,
        )


def complete(messages, sample=False):
    global _count, _tokens, _reported
    key = os.getenv("MODEL_API_KEY", "").strip()
    if not (BASE and MODEL and key):
        raise ValueError("Set API_BASE, MODEL, and MODEL_API_KEY before inference")
    request = dict(
        model=MODEL,
        messages=messages,
        temperature=0.7 if sample else 0,
        top_p=0.9 if sample else 1.0,
        response_format=dict(type="json_object"),
    )
    if len(messages) == 2:
        request["top_p"] = 1
        request["response_format"] = request.pop("response_format")
    if not hasattr(_local, "http"):
        _local.http = requests.Session()
    with _lock:
        if _limit is not None and _count >= _limit:
            raise RuntimeError("Request cap reached; incomplete run")
        _count += 1
    reply = _local.http.post(
        BASE + "/chat/completions",
        json=request,
        headers={"Authorization": "Bearer " + key},
        timeout=120,
        allow_redirects=False,
    )
    reply.raise_for_status()
    data = reply.json()
    tokens = (data.get("usage") or {}).get("total_tokens")
    if type(tokens) is int:
        with _lock:
            _reported += 1
            _tokens += tokens
    return json.loads(data["choices"][0]["message"]["content"])
