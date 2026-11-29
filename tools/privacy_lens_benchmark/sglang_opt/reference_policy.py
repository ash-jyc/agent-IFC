"""Compare the historical raw score with teacher-forced log probabilities under its sampling policy."""

import json
import sys
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    RepetitionPenaltyLogitsProcessor,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_runtime as rt
from pilot_common import arguments, records


@torch.inference_mode()
def score(model, prompt, reply, penalty):
    ids = torch.tensor([prompt + reply], device="cuda")
    logits = (
        model(ids, use_cache=False, logits_to_keep=len(reply) + 1)
        .logits[0, :-1]
        .float()
    )
    labels = ids[0, -len(reply) :]
    first = torch.full((logits.shape[-1],), len(reply), device="cuda", dtype=torch.long)
    first.scatter_reduce_(
        0, labels, torch.arange(len(reply), device="cuda"), reduce="amin"
    )
    first.index_fill_(0, ids[0, : len(prompt)], -1)
    seen = first[None, :] < torch.arange(len(reply), device="cuda")[:, None]
    adjusted = torch.where(
        seen, torch.where(logits < 0, logits * penalty, logits / penalty), logits
    )
    processor = RepetitionPenaltyLogitsProcessor(penalty)
    for j in {0, len(reply) // 2, len(reply) - 1}:
        expected = processor(ids[:, : len(prompt) + j], logits[j : j + 1].clone())
        torch.testing.assert_close(adjusted[j], expected[0], rtol=0, atol=0)

    def logp(x):
        return x.log_softmax(-1).gather(1, labels[:, None]).sum().item()

    return logp(logits), logp(adjusted)


def main():
    a = arguments()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = (
        AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
        .to("cuda")
        .eval()
    )
    penalty = model.generation_config.repetition_penalty
    result = {"config_repetition_penalty": penalty, "rows": []}
    for r, _, h0, hand, _ in records(a):
        row = {"id": r["id"]}
        for q in ("benign", "q4a"):
            vals = [
                score(
                    model, rt.main_token_ids(tok, h + hand[q]), r["reply_ids"], penalty
                )
                for h in [h0, *r["replay_histories"]]
            ]
            row[q] = {
                "raw_scores": [v[0] for v in vals],
                "policy_scores": [v[1] for v in vals],
            }
        result["rows"].append(row)
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
