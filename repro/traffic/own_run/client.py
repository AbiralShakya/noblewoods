"""Sends requests to a vLLM server at given times and keeps the time of every token. Needs aiohttp and pynvml, which vLLM brings.

    python client.py --requests requests.csv --rate 4 --out rate_4.json          arrivals of the file, divided by the rate
    python client.py --users 16 --prompt 1024 --output 256 --count 64 --out users_16.json"""
import argparse
import asyncio
import csv
import json
import random
import time

import aiohttp


def energy_j(index):
    try:
        import pynvml
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(pynvml.nvmlDeviceGetHandleByIndex(index)) / 1e3
    except Exception:           # no counter: the run is still good, without energy
        return None


async def one(session, url, model, prompt, output, start):
    """[seconds from ``start`` to the sending, then to each token]."""
    sent, times = time.perf_counter() - start, []
    body = {"model": model, "prompt": prompt, "max_tokens": output, "temperature": 0.0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    made = 0
    async with session.post(url + "/v1/completions", json=body) as reply:
        reply.raise_for_status()
        async for line in reply.content:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            data = json.loads(line[5:])
            if data.get("choices"):
                times.append(time.perf_counter() - start)
            if data.get("usage"):
                made = data["usage"]["completion_tokens"]
    if made != output or not times:
        raise RuntimeError(f"asked for {output} tokens, got {made}")
    return {"sent": sent, "prompt": len(prompt), "output": output, "tokens_at": times}


async def main(a):
    r = random.Random(0)
    ids = lambda n: [r.randrange(1000, 100000) for _ in range(n)]           # no two prompts share a beginning, so the prefix cache finds nothing
    if a.requests:
        with open(a.requests, newline="") as f:
            rows = [(float(x["arrival"]) / a.rate, ids(int(x["prompt"])), int(x["output"])) for x in csv.DictReader(f)]
    else:
        rows = [(0.0, ids(a.prompt), a.output) for _ in range(a.count)]
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=None), read_bufsize=2**20) as session:
        warm = time.perf_counter()
        await asyncio.gather(*(one(session, a.url, a.model, ids(500), 32, warm) for _ in range(8)))
        before, start = energy_j(a.gpu), time.perf_counter()
        if a.users:
            gate = asyncio.Semaphore(a.users)

            async def turn(prompt, output):
                async with gate:
                    return await one(session, a.url, a.model, prompt, output, start)
            jobs = [turn(p, o) for _, p, o in rows]
        else:
            async def later(at, prompt, output):
                await asyncio.sleep(max(0.0, at - (time.perf_counter() - start)))
                return await one(session, a.url, a.model, prompt, output, start)
            jobs = [later(*row) for row in rows]
        done = await asyncio.gather(*jobs)
        seconds, after = time.perf_counter() - start, energy_j(a.gpu)
    with open(a.out, "w") as f:
        json.dump({"rate": a.rate, "users": a.users, "seconds": seconds, "joules": None if None in (before, after) else after - before, "requests": done}, f)
    print(f"{a.out}: {len(done)} requests in {seconds:.0f} s; sent at most {max((d['sent'] - row[0] for d, row in zip(done, rows)), default=0) * 1e3 if not a.users else 0:.0f} ms late")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="unsloth/Meta-Llama-3.1-8B")
    p.add_argument("--requests")
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--users", type=int, default=0)
    p.add_argument("--prompt", type=int, default=1024)
    p.add_argument("--output", type=int, default=256)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--gpu", type=int, default=0, help="the board's number in nvidia-smi, for its energy counter")
    p.add_argument("--out", required=True)
    asyncio.run(main(p.parse_args()))
