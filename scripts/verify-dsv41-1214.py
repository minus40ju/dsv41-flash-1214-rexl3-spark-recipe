#!/usr/bin/env python3
"""Verify DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw quality, tool calling, and streaming TPS."""
import argparse
import json
import time
import urllib.request


def make_headers(api_key: str) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def post_chat(base_url: str, api_key: str, payload: dict, timeout: int = 420):
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=make_headers(api_key),
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw), time.perf_counter() - t0


def post_stream(base_url: str, api_key: str, payload: dict, timeout: int = 300):
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=make_headers(api_key),
    )
    t0 = time.perf_counter()
    ttft = None
    usage = None
    content = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            s = line.decode("utf-8", errors="replace").strip()
            if not s.startswith("data: "):
                continue
            data = s[6:]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if (c or r) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content.append(c)
    return {"ttft": ttft or 0.0, "total": time.perf_counter() - t0, "usage": usage or {}, "content": "".join(content)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8940/v1")
    p.add_argument("--api-key", default="")
    p.add_argument("--model", default="DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw")
    args = p.parse_args()

    print("=== 1. Smoke test ===")
    res, dt = post_chat(args.base_url, args.api_key, {
        "model": args.model,
        "messages": [{"role": "user", "content": "What is 17 * 24 - 19? Reply with only the integer."}],
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 32,
    })
    print(f"time={dt:.2f}s | content={res['choices'][0]['message'].get('content')!r} | usage={res.get('usage')}")

    print("\n=== 2. Reasoning (effort=high) ===")
    res_r, dt_r = post_chat(args.base_url, args.api_key, {
        "model": args.model,
        "messages": [{"role": "user", "content": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost?"}],
        "temperature": 1.0,
        "top_p": 1.0,
        "reasoning_effort": "high",
        "max_tokens": 512,
    })
    print(f"time={dt_r:.2f}s | content={res_r['choices'][0]['message'].get('content')!r} | usage={res_r.get('usage')}")

    print("\n=== 3. OpenAI Tool Calling ===")
    res_t, dt_t = post_chat(args.base_url, args.api_key, {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "Always use the provided tools when asked for live data."},
            {"role": "user", "content": "Check the weather in Denver, CO in fahrenheit."},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "unit"],
                },
            },
        }],
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 256,
    })
    print(f"time={dt_t:.2f}s | finish_reason={res_t['choices'][0].get('finish_reason')} | tool_calls={res_t['choices'][0]['message'].get('tool_calls')}")

    print("\n=== 4. Streaming Python Codegen (384 max_tokens) ===")
    res_s = post_stream(args.base_url, args.api_key, {
        "model": args.model,
        "messages": [{"role": "user", "content": "Write a clean, self-contained Python implementation of an LRU cache using a doubly linked list and hash map, with type hints and a brief docstring. Output only Python code."}],
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 384,
    })
    comp = res_s["usage"].get("completion_tokens", 0)
    decode_s = max(res_s["total"] - res_s["ttft"], 1e-6)
    decode_tps = (comp - 1) / decode_s if comp > 1 else comp / decode_s
    e2e_tps = comp / max(res_s["total"], 1e-6)
    print(f"TTFT={res_s['ttft']:.3f}s | total={res_s['total']:.2f}s | tokens={comp} | decode_tps={decode_tps:.2f} tok/s | e2e_tps={e2e_tps:.2f} tok/s")
    print(f"usage={res_s['usage']}")


if __name__ == "__main__":
    main()
