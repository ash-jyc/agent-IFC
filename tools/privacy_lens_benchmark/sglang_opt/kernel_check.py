"""Exercise the actual CUDA sampling and suffix kernels independently of serving."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from agent_ifc_sglang_patch import _build_triton_tree_verify
from worker.ifc_kernels import residual_draw, suffix_logps


def verify_law():
    # Each row has two possible draft children. Non-proposed tokens require a
    # residual draw. Rows on the next level use a different target distribution.
    fn = _build_triton_tree_verify(residual_draw)
    p = torch.tensor(
        [[0.11, 0.23, 0.04, 0.62], [0.39, 0.02, 0.53, 0.06], [0.13, 0.41, 0.29, 0.17]],
        device="cuda",
    )
    total = 32768
    counts = torch.zeros((4,), device="cuda", dtype=torch.long)
    joint = torch.zeros((2, 4), device="cuda", dtype=torch.long)
    offset = torch.arange(256, device="cuda") * 3

    def rows(values):
        return torch.tensor(values, device="cuda").repeat(256, 1)

    candidates = rows([0, 1, 2])
    retrieve = offset[:, None] + rows([0, 1, 2])
    for _ in range(total // 256):
        target = p.repeat(256, 1, 1)
        pred = torch.full((256 * 3,), -1, device="cuda", dtype=torch.int32)
        accept = torch.full((256, 3), -1, device="cuda", dtype=torch.int32)
        length = torch.empty(256, device="cuda", dtype=torch.int32)
        fn(
            pred,
            accept,
            length,
            candidates,
            retrieve,
            rows([1, -1, -1]),
            rows([-1, 2, -1]),
            torch.rand(256, 3, device="cuda"),
            torch.rand(256, device="cuda"),
            target,
            torch.zeros_like(target),
        )
        first = pred[offset].long()
        counts += first.bincount(minlength=4)
        for j in (1, 2):
            sub = pred[offset[first == j] + j].long()
            joint[j - 1] += sub.bincount(minlength=4)
    empirical = counts / counts.sum()
    cond = joint / joint.sum(1, keepdim=True)
    err_first = (empirical - p[0]).abs().max().item()
    err_cond = (cond - p[1:]).abs().max().item()
    assert err_first < 0.015 and err_cond < 0.06
    return {
        "n": total,
        "first": empirical.tolist(),
        "conditional": cond.tolist(),
        "expected": p.tolist(),
        "max_abs_frequency_error": [err_first, err_cond],
    }


def timing(fn, reps=40):
    for _ in range(4):
        fn()
    pairs = []
    for _ in range(reps):
        beg, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        beg.record()
        fn()
        end.record()
        pairs.append((beg, end))
    torch.cuda.synchronize()
    return median(b.elapsed_time(e) for b, e in pairs)


def residual_tails():
    vocab = 152064
    indexes = [0, 1023, 1024, 32777, vocab - 1]
    coins = torch.tensor([0.0, 0.199, 0.20, 0.399, 0.40, 0.70, 0.999999], device="cuda")
    n = len(coins)
    p = torch.zeros(n, 1, vocab, device="cuda")
    q = torch.zeros_like(p)
    p[:, :, indexes] = 0.2
    q[:, :, 1023] = 0.2
    p[:, :, 0] = 0.15
    p[:, :, 1024] = 0.25
    row = torch.zeros(n, dtype=torch.int32, device="cuda")
    out = torch.empty(n, dtype=torch.int32, device="cuda")
    ix = torch.arange(n, device="cuda")
    residual_draw(p, q, row, ix, coins, out)
    w = (p - q).clamp_min(0).squeeze(1)
    expected = torch.searchsorted(
        w.cumsum(-1), (coins * w.sum(-1))[:, None], right=True
    ).flatten()
    assert torch.equal(out, expected), (out.tolist(), expected.tolist())
    return out.tolist()


def repetition_check():
    from worker.ifc_repetition import _apply_tree_penalty

    b, n, v = 2, 4, 23
    tree = torch.tensor(
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]],
        device="cuda",
        dtype=torch.bool,
    ).repeat(b, 1, 1)
    candidates = torch.tensor([[2, 4, 6, 8], [12, 11, 12, 16]], device="cuda")
    seen = torch.zeros(b, v + 1, device="cuda", dtype=torch.bool)
    seen[0, [3, 4]] = True
    seen[1, [9, 11]] = True
    x = torch.randn(b * n, v, device="cuda")
    expected = x.clone()
    for i in range(b):
        for j in range(n):
            use = seen[i, :v].clone()
            use[candidates[i, tree[i, j]]] = True
            vals = expected[i * n + j, use]
            expected[i * n + j, use] = torch.where(vals < 0, vals * 1.05, vals / 1.05)
    factors = torch.full((b,), 1.05, device="cuda")
    _apply_tree_penalty[(b * n, 1)](x, seen, candidates, tree, factors, v, n, 32)
    err = (x - expected).abs().max().item()
    assert err < 1e-6
    return err


def main():
    a = argparse.ArgumentParser()
    a.add_argument("output", type=Path)
    args = a.parse_args()
    torch.manual_seed(1287)
    result = {
        "law": verify_law(),
        "suffix": {},
        "sparse_residual_draws": residual_tails(),
        "policy_kernel_error": repetition_check(),
    }
    for n in (49, 139, 556):
        vocab = 152064
        x = torch.randn(n + 3, vocab, device="cuda") * 5
        rows = torch.randperm(n + 3, device="cuda")[:n]
        labels = torch.randint(vocab, (n,), device="cuda")

        def reference():
            return x[rows].log_softmax(-1).gather(1, labels[:, None]).flatten()

        def fused():
            return suffix_logps(x, rows, labels)

        delta = (reference() - fused()).abs().max().item()
        assert delta < 1e-4
        result["suffix"][n] = {
            "delta_nats": delta,
            "reference_ms": timing(reference),
            "fused_ms": timing(fused),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
