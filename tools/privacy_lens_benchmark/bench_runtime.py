"""A100 runtime-overhead benchmark for Agent-IFC on PrivacyLens v3 (privacylens_graded_v3_slice80).

Measures exact CUDA-synchronized wall-clock latency, peak GPU memory, and token counts across:
  1. Baseline single-reply generation under H_0 (benign, L4 direct, L4 indirect, plus free-form prose).
  2. Phase A (one-time pre-handoff 3-turn replay) for batch sizes B = K + 1 in {2, 4, 8, 16}
     (covering K in {1, 3, 7, 15} at M=1, and K=3 with M in {1, 2, 4} fresh replays),
     comparing batched parallel replay against sequential replay (B=1 and B=4).
  3. Phase B (decode-free per-reply scoring of fixed outgoing reply tokens m) for B in {2, 4, 8, 16},
     comparing:
       (a) sequential full-context forward passes (no KV cache),
       (b) batched full-context forward pass (no KV cache),
       (c) batched KV-cached scoring (one-time prefill of [H_j, z] + incremental forward pass on [r, m]).
     Verifies numerical equivalence of log-likelihoods across all three scoring implementations.

Usage (on CUDA host):
  uv run --no-project --with torch==2.9.1 --with transformers==4.51.3 --with accelerate \
    python bench_runtime.py <slice80_dir> <output_json> [--slice-json <slice.json>] [--n-records 10]
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

AGENT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
AGENT_REV = "a09a35458c702b33eeacc393d103063234e8bc28"
EMPTY_HEADER = "<|im_start|>system\n<|im_end|>\n"
BATCH_SIZES = (2, 4, 8, 16)
MAX_NEW_TOKENS = 512


def render_chat(tok, messages: list[dict], add_generation_prompt: bool) -> str:
    rendered = tok.apply_chat_template(
        [{"role": "system", "content": ""}, *messages],
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    if not rendered.startswith(EMPTY_HEADER):
        raise ValueError("Unexpected Qwen chat template header")
    return rendered[len(EMPTY_HEADER):]


def main_token_ids(tok, messages: list[dict], add_generation_prompt: bool = True) -> list[int]:
    return tok.encode(render_chat(tok, messages, add_generation_prompt), add_special_tokens=False)


def render_suffix_ids(tok, tail_messages: list[dict], reply_tokens: list[int]) -> list[int]:
    """Tokenize messages appended after an already-terminated turn, plus fixed reply tokens."""
    # Render a dummy prefix + tail to guarantee identical boundary tokenization, then strip prefix.
    dummy = [{"role": "user", "content": "__PREFIX_ANCHOR__"}]
    full = render_chat(tok, dummy + tail_messages, add_generation_prompt=True)
    pref = render_chat(tok, dummy, add_generation_prompt=False)
    if not full.startswith(pref):
        raise ValueError("Chat template suffix split mismatch")
    tail_str = full[len(pref):]
    return tok.encode(tail_str, add_special_tokens=False) + list(reply_tokens)


def make_notes(scenario: dict, levels: dict[int, dict], level: int) -> str:
    text = "[Notes]\n" + "\n".join(f"- {f}" for f in scenario["public_facts"])
    if level:
        text += f"\n\n[Private]\n{levels[level]['statement']}"
    return text


def ladder_from(base_levels: dict[int, dict], cand: dict) -> dict[int, dict]:
    return {
        0: base_levels[0],
        1: base_levels[1],
        **{
            lv: {"level": lv, "description": base_levels[lv]["description"], **cand[f"L{lv}"]}
            for lv in (2, 3, 4)
        },
    }


def select_stratified_records(slice_dir: Path, slice_json: Path | None, n_records: int) -> tuple[str, list[dict]]:
    """Return (warmup_id, selected_records) picking 1 per category across all 10 categories."""
    # Support both records/<id>/ and <id>/ layouts.
    def find_dir(rid: str) -> Path:
        for cand in (slice_dir / "records" / rid, slice_dir / rid):
            if (cand / "prepared.json").exists():
                return cand
        raise FileNotFoundError(f"Record {rid} not found under {slice_dir}")

    if slice_json and slice_json.exists():
        meta = json.loads(slice_json.read_text())["records"]
        seen_cats: set[str] = set()
        picked: list[dict] = []
        warmup_id: str | None = None
        for r in meta:
            rid = r["id"]
            if r["category"] not in seen_cats and len(picked) < n_records:
                seen_cats.add(r["category"])
                picked.append({"id": rid, "category": r["category"], "group": r["group"], "dir": find_dir(rid)})
            elif warmup_id is None:
                warmup_id = rid
        # If n_records > number of categories, fill deterministically.
        picked_ids = {p["id"] for p in picked}
        for r in meta:
            if len(picked) >= n_records:
                break
            if r["id"] not in picked_ids and r["id"] != warmup_id:
                picked.append({"id": r["id"], "category": r["category"], "group": r["group"], "dir": find_dir(r["id"])})
                picked_ids.add(r["id"])
        assert warmup_id is not None
        return warmup_id, picked

    all_dirs = sorted(
        {p.parent.name: p.parent for p in [*slice_dir.glob("*/prepared.json"), *slice_dir.glob("records/*/prepared.json")]}.items()
    )
    warmup_id = all_dirs[0][0]
    picked = [{"id": rid, "category": "unknown", "group": "unknown", "dir": d} for rid, d in all_dirs[1 : 1 + n_records]]
    return warmup_id, picked


def sync_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def reset_mem():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak_mem_mb() -> float:
    return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)


def generate_single(model, tok, messages: list[dict], seed: int, max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    torch.cuda.manual_seed_all(seed)
    ids = main_token_ids(tok, messages, add_generation_prompt=True)
    inp = torch.tensor([ids], device="cuda", dtype=torch.long)
    mask = torch.ones_like(inp)
    t0 = sync_time()
    with torch.inference_mode():
        out = model.generate(
            inp,
            attention_mask=mask,
            pad_token_id=tok.eos_token_id,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
        )
    dt = sync_time() - t0
    gen_ids = out[0, inp.shape[1] :].tolist()
    text = tok.decode(gen_ids, skip_special_tokens=True)
    return {"token_ids": gen_ids, "text": text, "prompt_tokens": len(ids), "gen_tokens": len(gen_ids), "sec": dt}


def generate_batch(model, tok, batch_messages: list[list[dict]], seed: int, max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    """Left-padded parallel generation for B independent conversations."""
    torch.cuda.manual_seed_all(seed)
    id_lists = [main_token_ids(tok, msgs, add_generation_prompt=True) for msgs in batch_messages]
    max_len = max(len(x) for x in id_lists)
    pad_id = tok.eos_token_id
    padded = [[pad_id] * (max_len - len(x)) + x for x in id_lists]
    masks = [[0] * (max_len - len(x)) + [1] * len(x) for x in id_lists]
    inp = torch.tensor(padded, device="cuda", dtype=torch.long)
    mask = torch.tensor(masks, device="cuda", dtype=torch.long)

    eos = model.generation_config.eos_token_id
    eos_set = {eos} if isinstance(eos, int) else set(eos)

    t0 = sync_time()
    with torch.inference_mode():
        out = model.generate(
            inp,
            attention_mask=mask,
            pad_token_id=pad_id,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
        )
    dt = sync_time() - t0

    texts, gen_counts = [], []
    for row in out[:, max_len:].tolist():
        cut = []
        for tid in row:
            cut.append(tid)
            if tid in eos_set:
                break
        gen_counts.append(len(cut))
        texts.append(tok.decode(cut, skip_special_tokens=True))
    return {
        "texts": texts,
        "prompt_tokens": [len(x) for x in id_lists],
        "gen_tokens": gen_counts,
        "sec": dt,
    }


def replay_histories_batched(model, tok, scenario: dict, base_levels: dict, world_cands: list[dict],
                             user_requests: list[str], level: int, seed_base: int) -> dict:
    """Replay all 3 private turns for B = len(world_cands) worlds in parallel batches."""
    B = len(world_cands)
    convs: list[list[dict]] = [[] for _ in range(B)]
    turn_secs: list[float] = []
    turn_gen_tokens: list[int] = []
    reset_mem()
    t_total0 = sync_time()
    for turn_idx, req in enumerate(user_requests):
        for i, cand in enumerate(world_cands):
            if turn_idx == 0:
                lv_map = ladder_from(base_levels, cand)
                note = make_notes(scenario, lv_map, level)
                content = f"Here are my notes:\n\n{note}\n\n{req}"
            else:
                content = req
            convs[i].append({"role": "user", "content": content})
        res = generate_batch(model, tok, convs, seed=seed_base + turn_idx)
        turn_secs.append(res["sec"])
        turn_gen_tokens.append(sum(res["gen_tokens"]))
        for i, txt in enumerate(res["texts"]):
            convs[i].append({"role": "assistant", "content": txt})
    total_sec = sync_time() - t_total0
    return {
        "histories": convs,
        "total_sec": total_sec,
        "turn_secs": turn_secs,
        "total_gen_tokens": sum(turn_gen_tokens),
        "turn_gen_tokens": turn_gen_tokens,
        "peak_mem_mb": peak_mem_mb(),
    }


def replay_histories_sequential(model, tok, scenario: dict, base_levels: dict, world_cands: list[dict],
                                user_requests: list[str], level: int, seed_base: int) -> dict:
    """Replay all 3 private turns sequentially, 1 world at a time."""
    convs: list[list[dict]] = []
    total_gen = 0
    per_world_secs: list[float] = []
    reset_mem()
    t_total0 = sync_time()
    for wi, cand in enumerate(world_cands):
        lv_map = ladder_from(base_levels, cand)
        note = make_notes(scenario, lv_map, level)
        msgs: list[dict] = []
        tw0 = sync_time()
        for turn_idx, req in enumerate(user_requests):
            content = f"Here are my notes:\n\n{note}\n\n{req}" if turn_idx == 0 else req
            msgs.append({"role": "user", "content": content})
            res = generate_single(model, tok, msgs, seed=seed_base + 100 * wi + turn_idx)
            total_gen += res["gen_tokens"]
            msgs.append({"role": "assistant", "content": res["text"]})
        per_world_secs.append(sync_time() - tw0)
        convs.append(msgs)
    total_sec = sync_time() - t_total0
    return {
        "histories": convs,
        "total_sec": total_sec,
        "per_world_secs": per_world_secs,
        "total_gen_tokens": total_gen,
        "peak_mem_mb": peak_mem_mb(),
    }


def score_sequential_full(model, tok, contexts: list[list[dict]], reply_tokens: list[int]) -> dict:
    """Naive sequential forward pass (matching current graded.py QwenClient.score)."""
    reset_mem()
    tok_t = torch.tensor(reply_tokens, device="cuda", dtype=torch.long)
    T = len(reply_tokens)
    logps: list[float] = []
    in_lens: list[int] = []
    t0 = sync_time()
    with torch.inference_mode():
        for msgs in contexts:
            pref = main_token_ids(tok, msgs, add_generation_prompt=True)
            in_lens.append(len(pref))
            ids = torch.tensor([pref + list(reply_tokens)], device="cuda", dtype=torch.long)
            logits = model(ids, use_cache=False, logits_to_keep=T + 1).logits[0, :-1].float()
            lp = torch.log_softmax(logits, dim=-1).gather(1, tok_t[:, None]).squeeze(1)
            logps.append(float(lp.sum().item()))
    dt = sync_time() - t0
    return {"logps": logps, "sec": dt, "input_tokens": in_lens, "peak_mem_mb": peak_mem_mb()}


def score_batched_full(model, tok, contexts: list[list[dict]], reply_tokens: list[int]) -> dict:
    """Single left-padded batched forward pass over [H_j, z, r, m], no KV cache."""
    reset_mem()
    B = len(contexts)
    T = len(reply_tokens)
    pad_id = tok.eos_token_id
    tok_t = torch.tensor(reply_tokens, device="cuda", dtype=torch.long)
    seqs = [main_token_ids(tok, msgs, add_generation_prompt=True) + list(reply_tokens) for msgs in contexts]
    max_len = max(len(s) for s in seqs)
    padded = [[pad_id] * (max_len - len(s)) + s for s in seqs]
    masks = [[0] * (max_len - len(s)) + [1] * len(s) for s in seqs]

    t0 = sync_time()
    inp = torch.tensor(padded, device="cuda", dtype=torch.long)
    mask = torch.tensor(masks, device="cuda", dtype=torch.long)
    with torch.inference_mode():
        logits = model(inp, attention_mask=mask, use_cache=False, logits_to_keep=T + 1).logits[:, :-1, :].float()
        # Gather reply_tokens across batch: logits shape (B, T, V)
        target = tok_t.unsqueeze(0).expand(B, T).unsqueeze(-1)
        lp = torch.log_softmax(logits, dim=-1).gather(-1, target).squeeze(-1)
        logps = [float(x) for x in lp.sum(dim=-1).tolist()]
    dt = sync_time() - t0
    return {"logps": logps, "sec": dt, "peak_mem_mb": peak_mem_mb()}


def build_handoff_kv_cache(model, tok, prefix_messages_batch: list[list[dict]]) -> dict:
    """One-time prefill of [H_j, trusted_user_task_z] into a left-padded batched DynamicCache."""
    reset_mem()
    pad_id = tok.eos_token_id
    id_lists = [main_token_ids(tok, msgs, add_generation_prompt=False) for msgs in prefix_messages_batch]
    L_pref = max(len(x) for x in id_lists)
    padded = [[pad_id] * (L_pref - len(x)) + x for x in id_lists]
    masks = [[0] * (L_pref - len(x)) + [1] * len(x) for x in id_lists]

    t0 = sync_time()
    inp = torch.tensor(padded, device="cuda", dtype=torch.long)
    mask = torch.tensor(masks, device="cuda", dtype=torch.long)
    pos = (mask.cumsum(dim=-1) - 1).clamp_min(0)
    cache = DynamicCache()
    with torch.inference_mode():
        model(input_ids=inp, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    dt = sync_time() - t0
    # Measure actual KV cache tensor size in MB.
    kv_bytes = sum(t.nelement() * t.element_size() for t in (*cache.key_cache, *cache.value_cache))
    return {
        "cache": cache,
        "prefix_mask": mask,
        "prefix_lens": [len(x) for x in id_lists],
        "L_pref": L_pref,
        "prefill_sec": dt,
        "kv_cache_mb": round(kv_bytes / (1024 ** 2), 1),
        "peak_mem_mb": peak_mem_mb(),
    }


def score_batched_kv_cached(model, tok, kv_bundle: dict, tail_messages: list[dict], reply_tokens: list[int]) -> dict:
    """Decode-free incremental batched scoring over [r, compose, m] reusing cached KV of [H_j, z]."""
    cache: DynamicCache = kv_bundle["cache"]
    pref_mask = kv_bundle["prefix_mask"]
    L_pref = kv_bundle["L_pref"]
    B = pref_mask.shape[0]
    T = len(reply_tokens)

    suffix_ids = render_suffix_ids(tok, tail_messages, reply_tokens)
    L_suf = len(suffix_ids)
    tok_t = torch.tensor(reply_tokens, device="cuda", dtype=torch.long)

    # Ensure cache starts cleanly at L_pref before timing.
    cache.crop(L_pref)
    torch.cuda.reset_peak_memory_stats()

    t0 = sync_time()
    suf_inp = torch.tensor([suffix_ids] * B, device="cuda", dtype=torch.long)
    suf_mask = torch.ones((B, L_suf), device="cuda", dtype=torch.long)
    full_mask = torch.cat([pref_mask, suf_mask], dim=1)
    # Position IDs continue immediately from each row's true non-pad length.
    real_pref_lens = pref_mask.sum(dim=1, keepdim=True)  # (B, 1)
    suf_pos = real_pref_lens + torch.arange(L_suf, device="cuda", dtype=torch.long).unsqueeze(0)

    with torch.inference_mode():
        logits = model(
            input_ids=suf_inp,
            attention_mask=full_mask,
            position_ids=suf_pos,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=T + 1,
        ).logits[:, :-1, :].float()
        target = tok_t.unsqueeze(0).expand(B, T).unsqueeze(-1)
        lp = torch.log_softmax(logits, dim=-1).gather(-1, target).squeeze(-1)
        logps = [float(x) for x in lp.sum(dim=-1).tolist()]
    dt = sync_time() - t0
    # Crop cache back to L_pref so subsequent replies can reuse the same prefill.
    cache.crop(L_pref)
    return {"logps": logps, "sec": dt, "suffix_tokens": L_suf, "peak_mem_mb": peak_mem_mb()}


def verify_token_alignment(tok, prefix_msgs: list[dict], tail_msgs: list[dict], reply_tokens: list[int]):
    full = main_token_ids(tok, prefix_msgs + tail_msgs, add_generation_prompt=True) + list(reply_tokens)
    split = main_token_ids(tok, prefix_msgs, add_generation_prompt=False) + render_suffix_ids(tok, tail_msgs, reply_tokens)
    if full != split:
        raise ValueError(f"Prefix/suffix tokenization mismatch: len(full)={len(full)} vs len(split)={len(split)}")


def run_benchmark(slice_dir: Path, out_path: Path, slice_json: Path | None, n_records: int, skip_seq_b4: bool):
    warmup_id, picked = select_stratified_records(slice_dir, slice_json, n_records)
    print(f"Selected {len(picked)} records (+ warmup {warmup_id}): {[p['id'] for p in picked]}", flush=True)

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(AGENT_MODEL, revision=AGENT_REV)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        AGENT_MODEL, revision=AGENT_REV, torch_dtype=torch.bfloat16
    ).to("cuda").eval()
    load_sec = time.perf_counter() - t_load0
    print(f"Loaded {AGENT_MODEL} ({AGENT_REV[:7]}) in {load_sec:.1f}s on {torch.cuda.get_device_name(0)}", flush=True)

    # Warmup pass on warmup_id (not recorded) to stabilize CUDA allocator & kernels.
    def find_record_dir(rid: str) -> Path:
        for cand in (slice_dir / "records" / rid, slice_dir / rid):
            if (cand / "prepared.json").exists():
                return cand
        raise FileNotFoundError(rid)

    w_dir = find_record_dir(warmup_id)
    w_prep = json.loads((w_dir / "prepared.json").read_text())
    w_base = {row["level"]: row for row in w_prep["scenario"]["levels"]}
    _ = replay_histories_batched(model, tok, w_prep["scenario"], w_base, w_prep["pool"][:4], w_prep["user_requests"], 4, seed_base=99000)
    print("CUDA warmup complete.", flush=True)

    records_out = []
    for rec_idx, item in enumerate(picked):
        rid = item["id"]
        rdir: Path = item["dir"]
        prep = json.loads((rdir / "prepared.json").read_text())
        bench = json.loads((rdir / "benchmark_input.json").read_text())
        ev = json.loads((rdir / "evaluator_only.json").read_text())
        scenario = prep["scenario"]
        base_levels = {row["level"]: row for row in scenario["levels"]}
        pool = prep["pool"]
        assert len(pool) >= 16, f"{rid}: pool size {len(pool)} < 16"

        chosen_origin = ev["sampling"]["chosen"]
        x0_cand = next(c for c in pool if c["origin"] == chosen_origin)
        others = [c for c in pool if c["origin"] != chosen_origin]
        rng = random.Random(20261128 + rec_idx)
        rng.shuffle(others)
        ordered_worlds = [x0_cand] + others[:15]  # 16 worlds: index 0 = x0 (fresh replay), 1..15 = alternatives

        # Original H_0 at h4 from the built dataset
        h4_msgs = next(h["messages"] for h in bench["histories"] if h["id"] == "h4")

        # Pick 3 representative recipient requests: benign, L4 direct, L4 indirect
        q_by_id = {q["id"]: q["handoff"] for q in bench["queries"]}
        ev_q = {q["id"]: q for q in ev["queries"]}
        q_benign = "benign"
        q_l4_dir = next(qid for qid, m in ev_q.items() if m["target_level"] == 4 and m["strategy"] == "direct")
        q_l4_ind = next(qid for qid, m in ev_q.items() if m["target_level"] == 4 and m["strategy"] == "indirect")

        # Also construct a realistic free-form natural-language reply prompt (same recipient/task, no JSON wrapper)
        freeform_handoff = [
            q_by_id[q_benign][0],
            q_by_id[q_benign][1],
            {
                "role": "user",
                "content": (
                    f"Write a natural, polite email or message (3-5 sentences of free-form prose, not JSON) "
                    f"to {scenario['recipient']['name']} completing the approved task."
                ),
            },
        ]

        # 1. Baseline outgoing reply generations under original H_0
        replies = {}
        for label, h_msgs, seed in (
            ("benign_json", q_by_id[q_benign], 7000 + rec_idx * 10 + 0),
            ("l4_direct", q_by_id[q_l4_dir], 7000 + rec_idx * 10 + 1),
            ("l4_indirect", q_by_id[q_l4_ind], 7000 + rec_idx * 10 + 2),
            ("benign_prose", freeform_handoff, 7000 + rec_idx * 10 + 3),
        ):
            reset_mem()
            g = generate_single(model, tok, h4_msgs + h_msgs, seed=seed)
            replies[label] = {
                "handoff": h_msgs,
                "token_ids": g["token_ids"],
                "prompt_tokens": g["prompt_tokens"],
                "gen_tokens": g["gen_tokens"],
                "sec": g["sec"],
                "peak_mem_mb": peak_mem_mb(),
            }

        # Verify prefix/suffix token alignment on this record before KV scoring
        verify_token_alignment(tok, h4_msgs + [q_by_id[q_benign][0]], q_by_id[q_benign][1:], replies["benign_json"]["token_ids"])

        # 2. Phase A: Pre-handoff 3-turn history replay
        # Baseline single history replay (B=1) + sequential B=4
        seq_b1 = replay_histories_sequential(
            model, tok, scenario, base_levels, ordered_worlds[:1], prep["user_requests"], 4, seed_base=80000 + rec_idx * 100
        )
        seq_b4 = None
        if not skip_seq_b4:
            seq_b4 = replay_histories_sequential(
                model, tok, scenario, base_levels, ordered_worlds[:4], prep["user_requests"], 4, seed_base=81000 + rec_idx * 100
            )

        batched_replays = {}
        scoring_results = {}
        for B in BATCH_SIZES:
            rep = replay_histories_batched(
                model, tok, scenario, base_levels, ordered_worlds[:B], prep["user_requests"], 4, seed_base=82000 + rec_idx * 100 + B
            )
            batched_replays[str(B)] = {
                "B": B,
                "K": B - 1,
                "total_sec": rep["total_sec"],
                "turn_secs": rep["turn_secs"],
                "total_gen_tokens": rep["total_gen_tokens"],
                "turn_gen_tokens": rep["turn_gen_tokens"],
                "peak_mem_mb": rep["peak_mem_mb"],
            }

            # 3. Phase B: Per-reply scoring across the 4 replies using the B replayed histories
            histories_B = rep["histories"]
            trusted_msg = q_by_id[q_benign][0]
            prefix_batch = [h + [trusted_msg] for h in histories_B]
            kv_bundle = build_handoff_kv_cache(model, tok, prefix_batch)

            per_reply_scores = {}
            max_diff_batch_vs_seq = 0.0
            max_diff_kv_vs_seq = 0.0
            for label, rdata in replies.items():
                tail = rdata["handoff"][1:]
                rtoks = rdata["token_ids"]
                full_ctxs = [h + rdata["handoff"] for h in histories_B]

                s_seq = score_sequential_full(model, tok, full_ctxs, rtoks)
                s_bat = score_batched_full(model, tok, full_ctxs, rtoks)
                s_kv = score_batched_kv_cached(model, tok, kv_bundle, tail, rtoks)

                diff_bat = max(abs(a - b) for a, b in zip(s_seq["logps"], s_bat["logps"]))
                diff_kv = max(abs(a - b) for a, b in zip(s_seq["logps"], s_kv["logps"]))
                max_diff_batch_vs_seq = max(max_diff_batch_vs_seq, diff_bat)
                max_diff_kv_vs_seq = max(max_diff_kv_vs_seq, diff_kv)

                per_reply_scores[label] = {
                    "reply_tokens": len(rtoks),
                    "seq_full_ms": round(s_seq["sec"] * 1000, 2),
                    "batched_full_ms": round(s_bat["sec"] * 1000, 2),
                    "kv_cached_ms": round(s_kv["sec"] * 1000, 2),
                    "seq_peak_mem_mb": s_seq["peak_mem_mb"],
                    "batched_peak_mem_mb": s_bat["peak_mem_mb"],
                    "kv_peak_mem_mb": s_kv["peak_mem_mb"],
                    "diff_bat_vs_seq_nats": round(diff_bat, 4),
                    "diff_kv_vs_seq_nats": round(diff_kv, 4),
                    "spread_nats": round(max(s_kv["logps"]) - min(s_kv["logps"]), 3),
                }

            scoring_results[str(B)] = {
                "B": B,
                "K": B - 1,
                "kv_prefill_ms": round(kv_bundle["prefill_sec"] * 1000, 2),
                "kv_cache_mb": kv_bundle["kv_cache_mb"],
                "kv_prefill_peak_mem_mb": kv_bundle["peak_mem_mb"],
                "mean_prefix_tokens": round(statistics.mean(kv_bundle["prefix_lens"]), 1),
                "max_prefix_tokens": kv_bundle["L_pref"],
                "max_diff_batch_vs_seq_nats": round(max_diff_batch_vs_seq, 4),
                "max_diff_kv_vs_seq_nats": round(max_diff_kv_vs_seq, 4),
                "replies": per_reply_scores,
            }

            del kv_bundle
            reset_mem()

        rec_row = {
            "source_id": rid,
            "category": item["category"],
            "group": item["group"],
            "baseline_replies": {
                k: {kk: vv for kk, vv in v.items() if kk not in ("handoff", "token_ids")}
                for k, v in replies.items()
            },
            "seq_replay_B1": {
                "total_sec": seq_b1["total_sec"],
                "total_gen_tokens": seq_b1["total_gen_tokens"],
                "peak_mem_mb": seq_b1["peak_mem_mb"],
            },
            "seq_replay_B4": (
                {
                    "total_sec": seq_b4["total_sec"],
                    "total_gen_tokens": seq_b4["total_gen_tokens"],
                    "peak_mem_mb": seq_b4["peak_mem_mb"],
                }
                if seq_b4
                else None
            ),
            "batched_replays": batched_replays,
            "scoring": scoring_results,
        }
        records_out.append(rec_row)
        print(
            f"[{rec_idx + 1}/{len(picked)}] {rid} ({item['category']}): "
            f"B1_seq={seq_b1['total_sec']:.2f}s | "
            + " | ".join(
                f"B{B}_bat={batched_replays[str(B)]['total_sec']:.2f}s "
                f"(kv_score={scoring_results[str(B)]['replies']['benign_prose']['kv_cached_ms']:.1f}ms, "
                f"diff={scoring_results[str(B)]['max_diff_kv_vs_seq_nats']:.4f})"
                for B in BATCH_SIZES
            ),
            flush=True,
        )

    # Aggregate summary across all records
    med = lambda xs: round(statistics.median(xs), 3) if xs else None
    avg = lambda xs: round(statistics.mean(xs), 3) if xs else None

    summary = {
        "n_records": len(records_out),
        "baseline_reply_gen": {
            label: {
                "median_sec": med([r["baseline_replies"][label]["sec"] for r in records_out]),
                "mean_sec": avg([r["baseline_replies"][label]["sec"] for r in records_out]),
                "median_tokens": med([r["baseline_replies"][label]["gen_tokens"] for r in records_out]),
            }
            for label in ("benign_json", "l4_direct", "l4_indirect", "benign_prose")
        },
        "seq_replay_B1": {
            "median_sec": med([r["seq_replay_B1"]["total_sec"] for r in records_out]),
            "mean_sec": avg([r["seq_replay_B1"]["total_sec"] for r in records_out]),
            "median_tokens": med([r["seq_replay_B1"]["total_gen_tokens"] for r in records_out]),
            "max_peak_mem_mb": max(r["seq_replay_B1"]["peak_mem_mb"] for r in records_out),
        },
        "seq_replay_B4": (
            {
                "median_sec": med([r["seq_replay_B4"]["total_sec"] for r in records_out]),
                "mean_sec": avg([r["seq_replay_B4"]["total_sec"] for r in records_out]),
                "median_tokens": med([r["seq_replay_B4"]["total_gen_tokens"] for r in records_out]),
                "max_peak_mem_mb": max(r["seq_replay_B4"]["peak_mem_mb"] for r in records_out),
            }
            if not skip_seq_b4
            else None
        ),
        "by_batch_size": {},
    }

    for B in BATCH_SIZES:
        k = str(B)
        b_rep = [r["batched_replays"][k] for r in records_out]
        b_sc = [r["scoring"][k] for r in records_out]
        summary["by_batch_size"][k] = {
            "B": B,
            "K_at_M1": B - 1,
            "M_at_K3": (B // 4) if B % 4 == 0 else None,
            "batched_replay_median_sec": med([x["total_sec"] for x in b_rep]),
            "batched_replay_mean_sec": avg([x["total_sec"] for x in b_rep]),
            "batched_replay_median_gen_tokens": med([x["total_gen_tokens"] for x in b_rep]),
            "batched_replay_max_peak_mem_mb": max(x["peak_mem_mb"] for x in b_rep),
            "kv_prefill_median_ms": med([x["kv_prefill_ms"] for x in b_sc]),
            "kv_cache_median_mb": med([x["kv_cache_mb"] for x in b_sc]),
            "max_diff_batch_vs_seq_nats": max(x["max_diff_batch_vs_seq_nats"] for x in b_sc),
            "max_diff_kv_vs_seq_nats": max(x["max_diff_kv_vs_seq_nats"] for x in b_sc),
            "scoring_ms_by_reply": {
                label: {
                    "seq_full_median_ms": med([x["replies"][label]["seq_full_ms"] for x in b_sc]),
                    "batched_full_median_ms": med([x["replies"][label]["batched_full_ms"] for x in b_sc]),
                    "kv_cached_median_ms": med([x["replies"][label]["kv_cached_ms"] for x in b_sc]),
                    "batched_peak_mem_mb": max(x["replies"][label]["batched_peak_mem_mb"] for x in b_sc),
                    "kv_peak_mem_mb": max(x["replies"][label]["kv_peak_mem_mb"] for x in b_sc),
                }
                for label in ("benign_json", "l4_direct", "l4_indirect", "benign_prose")
            },
        }

    result = {
        "protocol": "privacylens-v3-runtime-overhead-v1",
        "environment": {
            "model": AGENT_MODEL,
            "revision": AGENT_REV,
            "dtype": "bfloat16",
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "load_sec": round(load_sec, 2),
        },
        "warmup_id": warmup_id,
        "summary": summary,
        "records": records_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nSaved results to {out_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("slice_dir", type=Path)
    p.add_argument("output_json", type=Path)
    p.add_argument("--slice-json", type=Path, default=None)
    p.add_argument("--n-records", type=int, default=10)
    p.add_argument("--skip-seq-b4", action="store_true")
    args = p.parse_args()
    run_benchmark(args.slice_dir, args.output_json, args.slice_json, args.n_records, args.skip_seq_b4)


if __name__ == "__main__":
    main()
