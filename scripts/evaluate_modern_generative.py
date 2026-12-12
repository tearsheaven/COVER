"""Reuse the frozen audit runner with a new-architecture, explicit-token scorer."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main():
    wrapper = argparse.ArgumentParser(add_help=False)
    wrapper.add_argument("--legacy-root", type=Path, required=True)
    wrapper.add_argument("--smoke-model", type=Path)
    wrapper.add_argument("--smoke-output", type=Path)
    wrapper.add_argument("--engineering-probe", type=Path)
    wrapper.add_argument("--probe-model", type=Path)
    wrapper.add_argument("--probe-output", type=Path)
    wrapper.add_argument("--probe-task-batch-size", type=int, default=12)
    wrapper_args, rest = wrapper.parse_known_args()
    sys.path.insert(0, str(wrapper_args.legacy_root / "scripts/counterfactual"))
    import evaluate_common_view_qwen_verifier as legacy
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    class ModernSequenceScorer(legacy.QwenSequenceLikelihoodScorer):
        def __init__(self, model_path, *, min_pixels, max_pixels, precision, task_batch_size):
            if precision != "bfloat16":
                raise ValueError("declared new-model protocol requires BF16")
            self.processor = AutoProcessor.from_pretrained(
                model_path, min_pixels=min_pixels, max_pixels=max_pixels,
                local_files_only=True, trust_remote_code=False)
            self.processor.tokenizer.padding_side = "left"
            self.model = AutoModelForMultimodalLM.from_pretrained(
                model_path, device_map={"": 0}, dtype=torch.bfloat16,
                attn_implementation="sdpa", local_files_only=True,
                trust_remote_code=False).eval()
            self.task_batch_size = task_batch_size
            self.priors = {}

        @torch.inference_mode()
        def _score_task_batch(self, tasks):
            if not tasks:
                return []
            is_visual = [image is not None for image, _ in tasks]
            if any(is_visual) != all(is_visual):
                raise ValueError("do not mix visual and text-only tasks")
            visual = all(is_visual)
            kw = {"text": [self.render(visual)] * len(tasks), "padding": True, "return_tensors": "pt"}
            if visual:
                kw["images"] = [image for image, _ in tasks]
            prompt = self.processor(**kw)
            suffixes = self.processor.tokenizer(
                [" " + statement for _, statement in tasks], add_special_tokens=False)["input_ids"]
            if any(not s for s in suffixes):
                raise ValueError("empty candidate token sequence")
            sequences, token_types = [], {}
            for i, suffix in enumerate(suffixes):
                active = prompt["attention_mask"][i].bool()
                prefix = prompt["input_ids"][i][active].tolist()
                sequences.append(prefix + suffix)
                for key in ("token_type_ids", "mm_token_type_ids"):
                    if key in prompt:
                        token_types.setdefault(key, []).append(prompt[key][i][active].tolist() + [0] * len(suffix))
            maxlen = max(map(len, sequences))
            pad = self.processor.tokenizer.pad_token_id
            if pad is None:
                raise ValueError("processor must provide an explicit pad token")
            ids = torch.full((len(tasks), maxlen), pad, dtype=torch.long)
            attention = torch.zeros_like(ids)
            for i, sequence in enumerate(sequences):
                ids[i, -len(sequence):] = torch.tensor(sequence)
                attention[i, -len(sequence):] = 1
            inputs = {k: v for k, v in prompt.items() if k not in
                      {"input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids", "position_ids"}}
            inputs.update(input_ids=ids, attention_mask=attention)
            for key, values in token_types.items():
                tensor = torch.zeros_like(ids)
                for i, row in enumerate(values):
                    tensor[i, -len(row):] = torch.tensor(row)
                inputs[key] = tensor
            inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            keep = max(map(len, suffixes)) + 1
            logits = self.model(**inputs, logits_to_keep=keep, use_cache=False).logits
            result = []
            for i, suffix in enumerate(suffixes):
                count = len(suffix)
                targets = inputs["input_ids"][i, -count:]
                expected = torch.tensor(suffix, device=targets.device)
                if not torch.equal(targets, expected):
                    raise AssertionError("completion-target mask mismatch")
                result.append(float(legacy.mean_completion_log_likelihood(
                    logits[i, -(count + 1):-1], targets).cpu()))
            return result

    legacy.QwenSequenceLikelihoodScorer = ModernSequenceScorer
    legacy.SEQUENCE_PROMPT_VERSION = "common_view_explicit_candidate_tokens_v2"
    if wrapper_args.engineering_probe:
        from PIL import Image
        import itertools
        tasks = json.loads(wrapper_args.engineering_probe.read_text())
        scorer = ModernSequenceScorer(str(wrapper_args.probe_model), min_pixels=448**2,
                                      max_pixels=448**2, precision="bfloat16", task_batch_size=wrapper_args.probe_task_batch_size)
        universe = list(itertools.combinations(range(16), 2))
        images, texts = [], []
        for item in tasks:
            with Image.open(item["image_path"]) as handle:
                image = handle.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC)
            images.append(image)
            texts.append(item["candidates"])
            for index in [0, 31, 79]:
                for mode in ["delete", "insert"]:
                    images.append(legacy.common_view_intervene_image(image, universe[index], grid=4,
                                                                    mode=mode, replacement="mean"))
                    texts.append(item["candidates"])
        scorer.prepare_priors(texts)
        scorer.score(images[:1], texts[:1])
        torch.cuda.synchronize()
        start = time.perf_counter()
        scores = scorer.score(images, texts)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        if not np.isfinite(scores).all():
            raise ValueError("engineering probe produced nonfinite scores")
        result = {"kind": "fixed engineering equivalence/throughput probe, no truth labels or audit endpoints",
                  "scores": scores.tolist(), "predictions": scores.argmax(-1).tolist(),
                  "seconds": seconds, "views": len(images), "max_cuda_memory": torch.cuda.max_memory_allocated()}
        wrapper_args.probe_output.parent.mkdir(parents=True, exist_ok=True)
        wrapper_args.probe_output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"probe_complete": True, "seconds": seconds, "views": len(images)}), flush=True)
        return
    if wrapper_args.smoke_model:
        from PIL import Image
        scorer = ModernSequenceScorer(str(wrapper_args.smoke_model), min_pixels=448**2,
                                      max_pixels=448**2, precision="bfloat16", task_batch_size=2)
        image = Image.new("RGB", (448, 448), (220, 60, 30))
        candidates = [["The image is red.", "The image is blue."]]
        scores = scorer.score([image], candidates)
        permuted = scorer.score([image], [candidates[0][::-1]])
        if not np.isfinite(scores).all() or not np.allclose(scores, permuted[:, ::-1], atol=1e-4, rtol=0):
            raise AssertionError("finite likelihood or candidate-order invariance failed")
        result = {"kind": "engineering smoke only, not benchmark evidence", "finite_scores": True,
                  "candidate_order_invariance": True, "precision": "bfloat16",
                  "score_shape": list(scores.shape), "max_cuda_memory_bytes": torch.cuda.max_memory_allocated()}
        if wrapper_args.smoke_output:
            wrapper_args.smoke_output.parent.mkdir(parents=True, exist_ok=True)
            wrapper_args.smoke_output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        return
    sys.argv = [sys.argv[0]] + rest
    legacy.main()
    output = Path(rest[rest.index("--output") + 1])
    result = json.loads(output.read_text())
    result["evidence_status"] = "new_inference"
    result["scoring_implementation"] = "explicit candidate-token suffix, prompt/image/padding excluded, no EOS target"
    result["scope"] = "fixed sequence scorer, thinking disabled; not a claim about native long-form reasoning"
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
