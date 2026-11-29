"""Private local pipe for exact one-world-at-a-time Transformers reference scores."""

import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    model = (
        AutoModelForCausalLM.from_pretrained(
            sys.argv[1], torch_dtype=torch.bfloat16, local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    from reference_pilot import rt, selected_token_logps

    tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)

    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        if "proposal_messages" in req:
            generation = rt.generate_single(
                model, tok, req["proposal_messages"], req["seed"]
            )
            print(json.dumps(generation["token_ids"]), flush=True)
            continue
        if "distribution_prompt" in req:
            prompt = torch.tensor([req["distribution_prompt"]], device="cuda")
            with torch.inference_mode():
                gen = model.generate(
                    prompt,
                    attention_mask=torch.ones_like(prompt),
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    max_new_tokens=1,
                    return_dict_in_generate=True,
                    output_scores=True,
                    pad_token_id=151645,
                )
                values, ids = gen.scores[0][0].float().log_softmax(-1).topk(32)
            print(
                json.dumps(dict(zip(ids.tolist(), values.tolist(), strict=True))),
                flush=True,
            )
            continue
        vec = [selected_token_logps(model, p, req["reply"]) for p in req["prompts"]]
        # Reproduce the frozen reference's FP32 CUDA reduction, including rounding.
        scores = [v.view(1, -1, 1).sum(1).item() for v in vec]
        span = max(scores) - min(scores)
        response = {"scores": scores, "range": span}
        if "tau" in req:
            response["block"] = span > req["tau"]
        if req.get("tokens"):
            response["token_logp"] = [v.tolist() for v in vec]
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
