# Reproducing COVER

[Project home](../README.md) · [Accepted paper](../paper/COVER.pdf) · [Machine-readable results](../results/summary.json)

## 1. Replay the reported statistics on a CPU

From the repository root in a fresh Python environment:

```bash
python -m pip install -r requirements.txt
python reproduce.py
python reproduce.py --json
```

The script reads the numerical arrays, **not** the summary JSON. Its first line checks strict candidate-to-image retrieval on 400 Winoground pairs. It checks all 800 within-image predictions before reporting 15.00% and 72.50%. This is the SigLIP2 row of Table 1, not the four-row table as a whole.

Next it replays all of Table 2 and six additional generative-verifier evaluations. Ranks, accuracy, flip and retention in the terminal are percentages. The JSON reports proportions and unrounded p-values. Values may differ in the last floating-point digits between platforms.

| File in `results/` | Meaning |
|---|---|
| `winoground_pairs.npy` | 400 SigLIP2 score matrices, each with two images and two candidates, in randomized pair order |
| `siglip2_{m2cqa,winoground,cii}.npz` | Primary family |
| `siglip2_heldout.npz` | M2CQA replication, separate from the primary family |
| `siglip2_dunhuang.npz` | Exploratory visible-entity task |
| `{qwen35,internvl35}_{m2cqa,winoground,cii}.npz` | Separate six-test generative family |

Each archive contains only numeric or Boolean arrays, with one row per originally correct decision in shuffled order. Source codes are local to each file. Do not join rows across models.

- `total`: number of decisions before conditioning on correctness. Accuracy is the retained row count divided by this total.
- `cluster`: integer source code. A source is an image for M2CQA, an official pair for Winoground, and a source image for CII-Bench or Dunhuang.
- `selected`: zero-based index into the 120 unordered pairs of row-major cells, in the order of `itertools.combinations(range(16), 2)`.
- `deletion`, `insertion`: decision-by-120 effects. For a fixed original winner, the margin is its score minus the largest alternative score on the **same** view. Deletion is the original margin minus the deleted-view margin; insertion is the inserted-view margin itself.
- `flip`, `retained`: whether the original prediction changed after deletion or stayed the same after insertion, respectively, at the selected mask. These indicators retain the original tie-breaking behavior.

The replay starts after selection and model scoring. It can check the statistics but cannot reconstruct the benchmarks or independently rerun model inference from these files. No image IDs, answer keys, benchmark text, raw image collection or model weights are included.

### How to read the test

The selected mask gets one point for each smaller effect and half a point for each tie, including itself. Divide by 120. Average the ranks within each source first, then across sources. For example, 519 correct Winoground decisions contribute **368** source means. Flip and retention instead average **over the 519 decisions**.

[Statistical routines](../paper/scripts/update_cover_results.py) implement the interpolated Bentkus bound and Holm step-down adjustment. The larger of the two endpoint p-values is the joint p-value. Do not pool the three primary tests with the six generative tests. Replication and exploratory rows have no Holm decision here. The single-run evaluator also prints a Hoeffding diagnostic; its standalone flag is not the paper's family-wise decision.

### Tests

```bash
python -m pip install pytest
python -m pytest -q tests/test_reproduction.py
```

These tests include rank ties, source weighting, the reported results and a comparison of the row-shift linear program with explicit cycle enumeration on 100 small matrices. They do not require torch. To run all intervention, selector and scoring tests, install the inference dependencies below and use `python -m pytest -q`.

## 2. Score images with the research code

Use a separate environment with CUDA for model inference. The original contrastive setup used Python 3.10, PyTorch 2.6 and Transformers 4.57.6. Select a PyTorch build compatible with your GPU. Obtain the assets from their providers and follow each provider's terms.

- [CLIP Surgery](https://github.com/xmed-lab/CLIP_Surgery): use the official code and CS-ViT-B/16 model. Set `CLIP_SURGERY_ROOT` to the local checkout containing its `clip` package.
- [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-384): verifier used for the primary family.
- [M2CQA](https://huggingface.co/datasets/QCRI/M2CQA), [Winoground](https://huggingface.co/datasets/facebook/winoground) and [CII-Bench](https://huggingface.co/datasets/m-a-p/CII-Bench): obtain authorized local copies. Dunhuang is included as a numerical replay, not as an image release.

```bash
python -m pip install -r requirements-inference.txt
python -m pytest -q
S=scripts/counterfactual
MODEL=google/siglip2-base-patch16-384
mkdir -p runs
```

### Example: CII-Bench test split

Set `CII_PARQUET` to the 765-question **test** parquet with embedded image bytes, and `CLIP_SURGERY_ROOT` as above. The example uses the six answer options per question. Run from the repository root.

```bash
RUN=runs/cii
mkdir -p "$RUN"
python "$S/prepare_cii_common_view.py" \
  --parquet "$CII_PARQUET" --model "$MODEL" --image-root "$RUN/images" \
  --output-embeddings "$RUN/global.npz" --output-regions "$RUN/regions.npz"
python "$S/encode_clip_surgery_features.py" \
  --metadata "$RUN/global.npz" --image-root "$RUN/images" \
  --clip-surgery-root "$CLIP_SURGERY_ROOT" --output "$RUN/selector.npz"
python "$S/evaluate_common_view_exhaustive_interventions.py" \
  --embeddings "$RUN/global.npz" --regions "$RUN/regions.npz" \
  --image-root "$RUN/images" --model "$MODEL" --selector clip_surgery \
  --selector-cache "$RUN/selector.npz" --score-cache "$RUN/views.npz" \
  --topk 2 --replacement mean --partition development \
  --cluster-mode source_image --seed 7 --batch-size 256 --output "$RUN/report.json"
```

The evaluator's internal `development` flag denotes an accessible split, not the upstream CII-Bench split name. Use a fresh cache for each dataset, model, mask universe and replacement operator. If you reduce the batch size for memory, record it: mixed precision can change near-ties. A first run evaluates 240 modified views per decision.

### Other primary benchmarks

- **M2CQA**: `build_m2cqa_country_split.py` prepares country assignments. Check that the open evaluation subset is Jordan, Oman, Qatar and Tunisia (2,201) and that Iraq, Kuwait, Morocco and Sudan (1,955) are held out. The global encoder takes the original three-statement metadata JSON and the split manifest, not the generated binary pairs. Use `encode_m2cqa_siglip.py` and `encode_m2cqa_siglip_regions.py`, then the selector and evaluator above with `--cluster-mode image --seed 17`. The generic selector encoder is for open data only.
- **Winoground**: `prepare_winoground_protocol.py` expects a flattened parquet with two rows per pair, columns `id`, `image`, `choices`, and reversed numbered captions on the second row. Convert a licensed copy to this schema before running it. Use `reencode_open_protocol.py --domain caption` and the region encoder. Keep the two images together with `--cluster-mode winoground_pair --seed 27`.
- Run individual preparation scripts with `--help` for their path arguments. After producing the three reports, use the statistical routines as follows:

```bash
python paper/scripts/update_cover_results.py \
  --report Mtwo=runs/m2cqa/report.json --primary-prefix Mtwo \
  --report Wino=runs/winoground/report.json --primary-prefix Wino \
  --report Cii=runs/cii/report.json --primary-prefix Cii \
  --output runs/primary.tex
```

### Generative verifier

The optional [sequence scorer](../scripts/evaluate_modern_generative.py) uses the common-view runner with explicit candidate-token suffixes. Use a separate environment with Transformers 5.20.2, PyTorch, Accelerate and a compatible local Qwen3.5-4B or InternVL3.5-8B-HF checkpoint. For the CII-Bench inputs above, set `CHECKPOINT` to the local model directory and use a distinct output directory for each checkpoint:

```bash
GEN="runs/cii-$(basename "$CHECKPOINT")"
mkdir -p "$GEN"
python scripts/evaluate_modern_generative.py --legacy-root . \
  --model "$CHECKPOINT" --image-root "$RUN/images" --embeddings "$RUN/global.npz" \
  --regions "$RUN/regions.npz" --selector-cache "$RUN/selector.npz" \
  --score-cache "$GEN/views.npz" --output "$GEN/report.json" \
  --topk 2 --replacement mean --cluster-mode source_image --seed 20261024 \
  --precision bfloat16 --view-size 448 --scoring-mode sequence_likelihood_prior_corrected \
  --batch-size 4 --sequence-task-batch-size 12
```

The scorer subtracts each candidate's text-only prior from its mean candidate-token log likelihood, with thinking disabled. The original predictions and correct-source cohort are specific to each verifier. This is not free-form answer generation.
