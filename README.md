# PRISM — Core methodology

A concise PyTorch reference implementation accompanying **An interpretable multimodal morphomolecular model refines progression-risk stratification in early-stage endometrioid endometrial carcinoma** (*Frontiers in Cell and Developmental Biology*, 2026).

[Publication and supplementary material](https://doi.org/10.3389/fcell.2026.1945984)

## Overview

PRISM integrates whole-slide histopathology and pathway-level transcriptomic representations for progression-free survival (PFS) risk estimation.

```text
WSI embeddings (500 × 384)              Pathway tokens (236 × 6292)
           |                                       |
 Adaptive prototype learning              Pathway encoding
           |                                       |
  4 morphological prototypes  ------ Pathway–prototype alignment
                           |
                  Multimodal fusion
                           |
                   Cox log-risk score
```

## Scope

This compact reference is intended to explain the method and demonstrate its principal computational operations. The APL equations follow the archived original implementation; the surrounding encoder, fusion, contrastive objective and training example are simplified reconstructions. They have not been verified against the original study code or checkpoints. This is not the exact experimental reproduction package and does not reproduce the published performance. The original analysis code, locked configuration, preprocessing assets and published checkpoints are separate artifacts; this reference does not replace them. Do not load the original checkpoint into this reconstructed model or apply the published risk cut-point to its scores.

## Files

| File | Purpose |
| --- | --- |
| `model.py` | Morphological prototypes, pathway encoding, alignment and fusion |
| `losses.py` | Cox partial likelihood and auxiliary objectives |
| `preprocess.py` | Example train-fitted transcriptomic token construction |
| `config.json` | Reported core dimensions and settings, plus explicitly illustrative choices |
| `demo.py` | Synthetic forward pass, training and evaluation |

## Quick start

Python 3.10+ and PyTorch are required.

```bash
python -m pip install -r requirements.txt
python demo.py
```

The demo uses synthetic tensors with the published input dimensions; it does not download data, train on patient records or report study results. It demonstrates an optimization step and a separate synthetic evaluation.

## Input and output

- Histopathology: `[B, 500, 384]` precomputed WSI tokens. The study used tissue masking, 256 × 256 pixel patches at equivalent 20× magnification and a TCGA-development-only adapted pathology encoder. Raw-slide extraction, token selection and encoder adaptation are not implemented in this reference.
- Transcriptomics: `[B, 236, 6292]` aligned pathway-by-gene matrices. The study used Hallmark and KEGG Legacy gene sets (MSigDB 2025.1.Hs). `preprocess.py` illustrates train-fitted log transformation, standardisation and pathway masking, assuming that the fixed gene order and membership matrix are already provided.
- Outcome: observed PFS time and binary event indicator (1 = event, 0 = censored).
- Outputs: continuous Cox log-risk (higher = greater relative risk), patch-to-prototype assignments and pathway-to-prototype weights. Association weights are model-derived and are not causal or calibrated biological measurements.

## Study design

The study developed PRISM in TCGA-UCEC and evaluated the locked model in CPTAC-UCEC. All data-dependent preprocessing, training, model selection and threshold determination must exclude external validation data. The full-development-cohort refit and internal split-specific models are distinct. See the publication for the exact protocol and the supplementary tables for locked parameters.

## Data and citation

- TCGA-UCEC: https://portal.gdc.cancer.gov/projects/TCGA-UCEC
- CPTAC-UCEC: https://www.cancerimagingarchive.net/collection/cptac-ucec/
- MSigDB: https://www.gsea-msigdb.org/gsea/msigdb

Please cite the accompanying publication: https://doi.org/10.3389/fcell.2026.1945984.

Research use only; not a validated clinical decision tool. Original code and third-party components remain subject to their applicable licenses.
