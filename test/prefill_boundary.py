#!/usr/bin/env python3
"""Check the prefill-capacity boundary and post-request health of a live server.

Usage:
    python3 test/prefill_boundary.py [--url http://127.0.0.1:18080] [--model ID]

The exact-capacity case originally exposed two BF16 linear kernels with a
wrong reduction stride (64 blocks x 32 channels instead of 16 x 128), causing
out-of-range vector loads past the packed activation tile. That produced a
degenerate completion at capacity and poisoned later requests. This script
runs plain token prompts just below, at, and above prefill_capacity and checks
that a short chat request remains healthy after each boundary crossing.
"""

import argparse
import json
import pathlib
import sys
import urllib.error
import urllib.request


def request_json(url, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if data is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        return error.code, {"error": body}


def chat(base_url, model, timeout):
    status, response = request_json(
        base_url + "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is 2+2? Answer concisely."}],
            "max_tokens": 16,
            "temperature": 0,
        },
        timeout=timeout,
    )
    if status != 200:
        raise AssertionError(f"chat failed ({status}): {response!r}")
    answer = response["choices"][0]["message"].get("content") or ""
    if "4" not in answer:
        raise AssertionError(f"unexpected chat answer: {answer!r}")
    return answer


def completion(base_url, model, tokens, timeout):
    status, response = request_json(
        base_url + "/v1/completions",
        {
            "model": model,
            "prompt": " ".join(["a"] * tokens),
            "max_tokens": 1,
            "temperature": 0,
        },
        timeout=timeout,
    )
    if status != 200:
        raise AssertionError(f"completion of {tokens} tokens failed ({status}): {response!r}")
    if response.get("error"):
        raise AssertionError(f"completion of {tokens} tokens returned error: {response!r}")
    prompt_tokens = response.get("usage", {}).get("prompt_tokens")
    if prompt_tokens != tokens:
        raise AssertionError(
            f"prompt token count mismatch for {tokens}: got {prompt_tokens}"
        )
    choices = response.get("choices") or []
    if not choices or not choices[0].get("text"):
        raise AssertionError(f"empty completion for {tokens} tokens: {response!r}")
    return choices[0]["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--model", default="Qwen/Qwen3-Coder-Next-FP8")
    parser.add_argument("--capacity", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    base = args.url.rstrip("/")

    capacity = args.capacity
    if capacity is None:
        card = pathlib.Path(__file__).resolve().parent.parent / "model.json"
        try:
            config = json.loads(card.read_text())["presets"]["paged-chat"]["execution"]
            capacity = int(config["prefill_capacity"])
        except (OSError, KeyError, ValueError):
            capacity = 384

    status, response = request_json(base + "/v1/status", timeout=30)
    if status != 200:
        raise AssertionError(f"status failed ({status}): {response!r}")
    models = [entry for entry in response.get("data", []) if entry.get("id") == args.model]
    if not models:
        raise AssertionError(f"model {args.model!r} is not registered")
    if models[0].get("loom", {}).get("registration") != "ready":
        raise AssertionError(f"model registration is not ready: {models[0]!r}")

    chat(base, args.model, args.timeout)
    counts = [
        capacity - 1,
        capacity,
        capacity - 1,
        capacity - 2,
        capacity + 1,
        capacity + 16,
        capacity + 116,
    ]
    for tokens in counts:
        text = completion(base, args.model, tokens, args.timeout)
        if text == "!":
            raise AssertionError(f"degenerate completion at {tokens} prompt tokens")
        chat(base, args.model, args.timeout)
        print(f"prefill_boundary: {tokens} prompt tokens ok")
    print("prefill_boundary: ok")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"prefill_boundary: FAIL: {error}", file=sys.stderr)
        sys.exit(1)
