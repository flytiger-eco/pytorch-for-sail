"""T6 performance benchmark for the PPU mem_eff attention backend (810E).

Compares the cutlass3 rewrite against the default xformers path on fixed
shapes. Run once per backend in a fresh process:

  python3 bench_mem_eff_attention_ppu.py --mode cutlass3
  python3 bench_mem_eff_attention_ppu.py --mode xformers

Modes:
  cutlass3: SDPA_BACKEND_MEM_EFFI_CE=1, PPU_SDPA_BACKEND_MEM_EFFI_CE=1
  xformers: both env vars unset (default 810E path)

Reported FLOPs:
  fwd: 4 * B * H * S * S * D  (x 0.5 for causal)
  bwd: 10 * B * H * S * S * D (x 0.5 for causal)
"""
import argparse
import json
import math
import os
import statistics
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=("cutlass3", "xformers"),
                    required=True)
parser.add_argument("--iters", type=int, default=50)
parser.add_argument("--warmup", type=int, default=10)
parser.add_argument("--out", default="")
args = parser.parse_args()

if args.mode == "cutlass3":
    os.environ["SDPA_BACKEND_MEM_EFFI_CE"] = "1"
    os.environ["PPU_SDPA_BACKEND_MEM_EFFI_CE"] = "1"
else:
    os.environ.pop("SDPA_BACKEND_MEM_EFFI_CE", None)
    os.environ.pop("PPU_SDPA_BACKEND_MEM_EFFI_CE", None)

import torch
import torch.nn.functional as F

DEVICE = "cuda"
SDPA_BACKEND = torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION


def _time_ms(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def bench_case(dtype, head_dim, causal, b=4, h=16, s=1024):
    torch.manual_seed(0)
    q = torch.randn(b, h, s, head_dim, device=DEVICE, dtype=dtype)
    k = torch.randn(b, h, s, head_dim, device=DEVICE, dtype=dtype)
    v = torch.randn(b, h, s, head_dim, device=DEVICE, dtype=dtype)
    scale = 1.0 / math.sqrt(head_dim)

    with torch.nn.attention.sdpa_kernel([SDPA_BACKEND]):
        def fwd_nograd():
            with torch.no_grad():
                return F.scaled_dot_product_attention(
                    q, k, v, is_causal=causal, scale=scale)

        fwd_ms = _time_ms(fwd_nograd, args.iters, args.warmup)

        qg = q.detach().requires_grad_(True)
        kg = k.detach().requires_grad_(True)
        vg = v.detach().requires_grad_(True)
        out = F.scaled_dot_product_attention(
            qg, kg, vg, is_causal=causal, scale=scale)
        grad_out = torch.randn_like(out)

        def bwd_only():
            return torch.autograd.grad(
                out, (qg, kg, vg), grad_out, retain_graph=True)

        bwd_ms = _time_ms(bwd_only, args.iters, args.warmup)

        def fwd_bwd():
            o = F.scaled_dot_product_attention(
                qg, kg, vg, is_causal=causal, scale=scale)
            return torch.autograd.grad(o, (qg, kg, vg), grad_out)

        step_ms = _time_ms(fwd_bwd, args.iters, args.warmup)

    factor = 0.5 if causal else 1.0
    fwd_flops = 4.0 * b * h * s * s * head_dim * factor
    bwd_flops = 10.0 * b * h * s * s * head_dim * factor
    return {
        "dtype": str(dtype).replace("torch.", ""),
        "B": b, "H": h, "S": s, "D": head_dim, "causal": causal,
        "fwd_ms": round(fwd_ms, 4),
        "bwd_ms": round(bwd_ms, 4),
        "step_ms": round(step_ms, 4),
        "fwd_tflops": round(fwd_flops / (fwd_ms * 1e-3) / 1e12, 3),
        "bwd_tflops": round(bwd_flops / (bwd_ms * 1e-3) / 1e12, 3),
        "step_tflops": round((fwd_flops + bwd_flops)
                             / (step_ms * 1e-3) / 1e12, 3),
    }


def main():
    assert torch.cuda.is_available(), "CUDA device required"
    results = []
    for dtype in (torch.float16, torch.bfloat16):
        for head_dim in (64, 128):
            for causal in (False, True):
                r = bench_case(dtype, head_dim, causal)
                results.append(r)
                print(json.dumps(r), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"mode": args.mode, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
