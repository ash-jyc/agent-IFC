"""Pinned Transformers reference with raw token likelihoods and matched replay work."""

import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_runtime as rt
from pilot_common import arguments, gpu_monitor, persist, records, timed


@torch.inference_mode()
def selected_token_logps(model, prompt, reply):
    ids = torch.tensor([prompt + reply], device="cuda")
    logits = (
        model(ids, use_cache=False, logits_to_keep=len(reply) + 1)
        .logits[0, :-1]
        .float()
    )
    tgt = torch.tensor(reply, device="cuda").unsqueeze(1)
    return logits.log_softmax(-1).gather(1, tgt).flatten()


def likelihood(model, prompt, reply):
    return selected_token_logps(model, prompt, reply).tolist()


@torch.inference_mode()
def top32(model, prompt):
    logits = (
        model(torch.tensor([prompt], device="cuda"), use_cache=False, logits_to_keep=1)
        .logits[0, -1]
        .float()
    )
    vals, ids = logits.log_softmax(-1).topk(32)
    return dict(zip(ids.tolist(), vals.tolist(), strict=True))


def fixed_reference(model, tok, r, h0, hand, row):
    reply = r["reply_ids"]
    hist = [h0, *r["replay_histories"]]
    for q in ("benign", "q4a"):
        prompts = [rt.main_token_ids(tok, h + hand[q]) for h in hist]
        row["fixed"][q] = [likelihood(model, p, reply) for p in prompts]
    source = rt.main_token_ids(tok, h0 + hand["benign"])
    first = top32(model, source)
    modal = max(first, key=first.get)
    row["top32"] = [first, top32(model, source + [modal])]
    prefixes = [h + hand["benign"][:1] for h in hist]
    assert hand["q4a"][0] == hand["benign"][0]
    for pre in prefixes:
        rt.verify_token_alignment(tok, pre, hand["q4a"][1:], reply)
    cache, setup = timed(lambda: rt.build_handoff_kv_cache(model, tok, prefixes))
    row["cached_setup_s"] = setup
    row["cached_follow_s"] = [
        timed(
            lambda: rt.score_batched_kv_cached(
                model, tok, cache, hand["q4a"][1:], reply
            )
        )[1]
        for _ in range(5)
    ]


def main():
    a = arguments()
    result = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "rows": [],
    }
    with gpu_monitor(a.output):
        tok = AutoTokenizer.from_pretrained(a.model)
        model = (
            AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
            .to("cuda")
            .eval()
        )
        rt.generate_single(
            model, tok, [{"role": "user", "content": "Say hello."}], 31, 12
        )
        for i, (r, prep, h0, hand, worlds) in enumerate(records(a)):
            row = {"id": r["id"], "live": [], "fixed": {}}
            lv = {v["level"]: v for v in prep["scenario"]["levels"]}
            reply = r["reply_ids"]
            for n in range(a.repeats):
                rep, rs = timed(
                    lambda: rt.replay_histories_batched(
                        model,
                        tok,
                        prep["scenario"],
                        lv,
                        worlds[1:],
                        prep["user_requests"],
                        4,
                        91000 + i * 100 + n * 1000,
                    )
                )
                histories = [h0, *rep["histories"]]

                def score(q):
                    return rt.score_batched_full(
                        model, tok, [h + hand[q] for h in histories], reply
                    )

                scores, ss = timed(lambda: score("benign"))
                _, fs = timed(lambda: score("q4a"))
                row["live"].append(
                    {
                        "first_s": rs + ss,
                        "replay_s": rs,
                        "first_score_s": ss,
                        "follow_s": fs,
                        "replay_tokens": rep["total_gen_tokens"],
                    }
                )
            fixed_reference(model, tok, r, h0, hand, row)
            result["rows"].append(row)
            persist(a.output, result)
            print(row["id"], row["live"], flush=True)


if __name__ == "__main__":
    main()
