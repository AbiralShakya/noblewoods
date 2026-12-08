"""Fetch a HuggingFace model's config.json plus a few weight tensors WITHOUT downloading the checkpoint.

Uses HTTP range requests against the safetensors file: read the 8-byte header length, the JSON
header, then only the byte ranges of the requested tensors. Writes a small, valid safetensors file
into the standard HF cache layout so `workloads.weight_stats` finds it as a real checkpoint.

    python3 scripts/fetch_hf_slice.py Qwen/Qwen3-0.6B --layers 0 --proj q_proj gate_proj
"""
import argparse, json, os, struct, sys, urllib.request
from pathlib import Path


def _get(url: str, rng: str = "") -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={rng}"} if rng else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", help="HF repo id, e.g. Qwen/Qwen3-0.6B")
    ap.add_argument("--layers", type=int, nargs="+", default=[0])
    ap.add_argument("--proj", nargs="+", default=["q_proj"])
    a = ap.parse_args(argv)

    base = f"https://huggingface.co/{a.repo}/resolve/main"
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
    snap = hub / f"models--{a.repo.replace('/', '--')}" / "snapshots" / "range-slice"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_bytes(_get(f"{base}/config.json"))

    try:  # sharded checkpoints list tensor -> shard in an index file
        weight_map = json.loads(_get(f"{base}/model.safetensors.index.json"))["weight_map"]
    except Exception:
        weight_map = {}
    headers = {}

    def shard_header(shard: str):
        if shard not in headers:
            u = f"{base}/{shard}"
            n = struct.unpack("<Q", _get(u, "0-7"))[0]
            headers[shard] = (u, json.loads(_get(u, f"8-{8 + n - 1}")), 8 + n)
        return headers[shard]

    out_hdr, blobs, off = {}, [], 0
    for li in a.layers:
        for pk in a.proj:
            part = "self_attn" if pk in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            key = pk if pk.startswith("model.") else f"model.layers.{li}.{part}.{pk}.weight"
            url, header, data_base = shard_header(weight_map.get(key, "model.safetensors"))
            if key not in header:
                print(f"skip {key}: not found", file=sys.stderr)
                continue
            m = header[key]
            s, e = m["data_offsets"]
            blob = _get(url, f"{data_base + s}-{data_base + e - 1}")
            assert len(blob) == e - s, f"short read for {key}"
            out_hdr[key] = {"dtype": m["dtype"], "shape": m["shape"], "data_offsets": [off, off + len(blob)]}
            blobs.append(blob)
            off += len(blob)
            print(f"{key}: {m['dtype']} {m['shape']} ({len(blob) / 1e6:.1f} MB)")
    hb = json.dumps(out_hdr).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(snap / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
    print(f"wrote {snap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
