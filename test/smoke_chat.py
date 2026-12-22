#!/usr/bin/env python3
"""End-to-end smoke checks for a locally served Qwen3-Coder-Next-FP8 model.

Usage:
    python3 test/smoke_chat.py [--url http://127.0.0.1:18080] [--model ID]

The first request after server startup materializes the checkpoint and can take
minutes when the host-paged expert banks are cold; run this after the model
reports registration=ready and parameters.primary.phase=ready or allow enough
time for warmup.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request


def request_json(url, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if data is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def chat(base_url, model, payload, timeout=300):
    return request_json(
        base_url + "/v1/chat/completions",
        {"model": model, **payload},
        timeout=timeout,
    )


def completion_text(response):
    choice = response["choices"][0]
    return choice["message"].get("content") or ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--model", default="Qwen/Qwen3-Coder-Next-FP8")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    base = args.url.rstrip("/")

    status = request_json(base + "/v1/status", timeout=30)
    models = [entry for entry in status.get("data", []) if entry.get("id") == args.model]
    if not models:
        raise RuntimeError(f"model {args.model!r} is not registered")
    loom = models[0].get("loom", {})
    if loom.get("registration") != "ready":
        raise RuntimeError(f"model registration is {loom.get('registration')!r}")

    response = chat(
        base,
        args.model,
        {
            "messages": [{"role": "user", "content": "What is 17*23? Answer concisely."}],
            "max_tokens": 16,
            "temperature": 0,
        },
        timeout=args.timeout,
    )
    answer = completion_text(response)
    if "391" not in answer:
        raise AssertionError(f"unexpected math answer: {answer!r}")

    response = chat(
        base,
        args.model,
        {
            "messages": [
                {"role": "user", "content": "My name is Alice."},
                {"role": "assistant", "content": "Hello Alice!"},
                {"role": "user", "content": "What is my name? Reply with one word."},
            ],
            "max_tokens": 8,
            "temperature": 0,
        },
        timeout=args.timeout,
    )
    answer = completion_text(response)
    if "Alice" not in answer:
        raise AssertionError(f"unexpected multi-turn answer: {answer!r}")

    response = chat(
        base,
        args.model,
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What is the weather in Paris? Use the get_weather tool.",
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "max_tokens": 48,
            "temperature": 0,
        },
        timeout=args.timeout,
    )
    choice = response["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    if choice.get("finish_reason") != "tool_calls" or len(calls) != 1:
        raise AssertionError(f"expected one tool call, got {choice!r}")
    function = calls[0].get("function", {})
    if function.get("name") != "get_weather":
        raise AssertionError(f"unexpected tool name: {function!r}")
    arguments = json.loads(function.get("arguments", "{}"))
    if arguments.get("city", "").lower() != "paris":
        raise AssertionError(f"unexpected tool arguments: {arguments!r}")

    print("smoke_chat: ok")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"smoke_chat: FAIL: {error}", file=sys.stderr)
        sys.exit(1)
