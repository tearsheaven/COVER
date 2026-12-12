<div align="center">

# COVER

**Correct for the Wrong Visual Reason?**<br>
**Common-View Intervention Certificates for Cultural Image Understanding**

**Accepted at AAAI 2027**

Zishan Xu<sup>1,3</sup> · Zilong Wang<sup>2</sup> · Wei Chen<sup>1,*</sup> · Jueting Liu<sup>1</sup> · Tingting Xu<sup>1</sup> · Zehua Wang<sup>1,3</sup>

<sup>1</sup> China University of Mining and Technology · <sup>2</sup> Beijing Jiaotong University<br>
<sup>3</sup> The University of British Columbia · <sup>*</sup> Corresponding author

[**Paper (PDF)**](paper/COVER.pdf) &nbsp; | &nbsp; [**Quick start**](#quick-start) &nbsp; | &nbsp; [**Results**](#results) &nbsp; | &nbsp; [**Run on images**](docs/reproduction.md) &nbsp; | &nbsp; [**BibTeX**](#citation)

</div>

## Did the model use the instrument or the scene?

A model can pick the right musician from a photograph without looking at the instrument. How much can we tell from its answer scores alone?

On **Winoground**, subtracting the mean score of each image from its candidate scores raises SigLIP2's strict candidate-to-image retrieval from **15.0% to 72.5%**. All **800** image-level answers stay the same. The model never sees a new pixel. We show exactly how far such row shifts can push the worst-case retrieval margin: the optimum is the negative maximum cycle mean of a graph built from the scores.

[![Figure 1: score calibration, truth-blind selection, common-view deletion and insertion, and the COVER test](assets/cover.png)](assets/cover.png)

**COVER** (Common-View Occlusion Verification with Exhaustive Ranks) tests what changes when we intervene on the image:

1. **Select** two grid cells without seeing the answer key. Fix the original prediction.
2. **Delete** the selected cells or **insert** only those cells into a mean-color background. Score every candidate on the same modified image.
3. **Rank** both effects against all 120 equal-area two-cell masks on a 4 × 4 grid. Test whether both mean ranks exceed the uniform reference, accounting for repeated decisions from the same source.

A certificate measures relative behavioral dependence under the specified verifier and intervention. It does not identify the region as the correct human rationale.

## Quick start

From the repository root, with Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

This runs offline on a CPU after installation. It recomputes the Winoground/SigLIP2 row of Table 1, all five rows of Table 2 and the six generative-verifier tests from the [released numerical outputs](results/). No images or model downloads are needed for this step.

```bash
python reproduce.py --json
python -m pip install pytest
python -m pytest -q tests/test_reproduction.py
```

For inference with your own data, see the [experiment guide](docs/reproduction.md) and [common-view evaluator](scripts/counterfactual/evaluate_common_view_exhaustive_interventions.py).

## Results

**CLIP Surgery selection, SigLIP2 verification.** Deletion and insertion are mean ranks in percent (uniform reference: 50). The test gives each active source equal weight.

| Primary benchmark | Active sources | Deletion | Insertion | Holm-adjusted p | Certificate |
|:--|--:|--:|--:|--:|:--|
| M2CQA open | 1,879 | **63.96** | **71.30** | 2.17e-33 | Yes |
| Winoground | 368 | **56.65** | **59.76** | 0.03347 | Yes |
| CII-Bench | 180 | 56.47 | 56.01 | 0.16826 | No |

On **1,955 held-out M2CQA images**, the same protocol gives **66.08 / 71.79** across 1,651 active sources. This replication is separate from the three primary tests. In a second family of six tests, both **Qwen3.5-4B** and **InternVL3.5-8B** meet the criterion on M2CQA only.

**What does 63.96 mean?** On open M2CQA, removing the selected cells typically reduces the original answer's margin more than removing a uniformly sampled pair. Yet only **6.12%** of originally correct answers flip. A drop in confidence need not change the winner.

[Full numerical results](results/summary.json) · [Inference and statistical details](docs/reproduction.md) · [Theory and replay tests](tests/test_reproduction.py)

## Citation

```bibtex
@inproceedings{xu2027cover,
  title     = {Correct for the Wrong Visual Reason? Common-View Intervention Certificates for Cultural Image Understanding},
  author    = {Xu, Zishan and Wang, Zilong and Chen, Wei and Liu, Jueting and Xu, Tingting and Wang, Zehua},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Accepted}
}
```

## License and attribution

The authors' code and documentation are available under the [MIT License](LICENSE). The PDF is the authors' accepted manuscript for AAAI 2027, shared under [AAAI's returned rights](https://aaai.org/aaai-publications/request-to-reproduce-copyrighted-materials/). The paper and its figure are not covered by the code license. Third-party data and model weights remain subject to their original terms.
