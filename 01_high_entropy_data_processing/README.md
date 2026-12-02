# High-Entropy Data Processing (Source-1)

**Hypergraph Propagation and Community Selection for Objects Retrieval**

This directory contains the Phase 1 (Years 1–4) open-source implementation of **Source-1 (High-Entropy Data Processing)** for the SW StarLab project (*Recognition, Action and Interaction Algorithms for Open-World Robot Service*).

It builds upon our NeurIPS 2021 work, *Hypergraph Propagation and Community Selection for Objects Retrieval* ([Project Page](https://sgvr.kaist.ac.kr/~guoyuan/hypergraph_propagation/)), to perform robust similarity-based diffusion and image retrieval on high-entropy, long-tailed data in open-world environments.

---

## 1. Environment Setup

Tested environment (TTA Certification benchmark):
- OS: Ubuntu 18.04
- Python: `3.8.12`
- TensorFlow: `2.13.1`
- NumPy: `1.24.3`

```bash
conda create -n starlab python=3.8
conda activate starlab

pip install tensorflow==2.13.1 numpy==1.24.3
conda install matplotlib scipy scikit-learn scikit-image opencv
```

---

## 2. Data Preparation

1. **Ground Truth & Benchmark Datasets**:
   - Evaluation is conducted on the **ROxford5k** (and optionally **RParis6k**) image retrieval benchmark (`Hard` protocol).
   - Ground-truth metadata files (`gnd_roxford5k.mat`, `gnd_rparis6k.mat`) are included under `data/`.
   - To download the original datasets and extract local/global DELG features, please refer to:
     - Revisited Oxford/Paris (`revisitop`): https://github.com/filipradenovic/revisitop
     - Oxford Buildings Dataset: https://www.robots.ox.ac.uk/~vgg/data/oxbuildings/
     - DELG feature extractor (`delf`): https://github.com/tensorflow/models/tree/master/research/delf

2. **Precomputed Features & Graphs**:
   - Due to GitHub file size limits, precomputed global DELG features (`features/`) and matching graphs (`graph/`) are not tracked in this repository.
   - Download `features/` and `graph/` from Google Drive (or generate matching graphs via offline pre-computing below) and place them inside `01_high_entropy_data_processing/` according to the directory structure below:
     - **`features/`**: https://drive.google.com/drive/folders/1nRWxXxNvh2TLTIVnkCRZOWOo-OXuHQhd?usp=sharing
     - **`graph/`**: https://drive.google.com/drive/folders/1-R_gBONGDNdeJnXtYqYPXPzlB8-GAUAG?usp=sharing
   - Optional CLI download using [`gdown`](https://github.com/wkentaro/gdown) (run inside `01_high_entropy_data_processing/`):
     ```bash
     pip install gdown
     gdown --folder https://drive.google.com/drive/folders/1nRWxXxNvh2TLTIVnkCRZOWOo-OXuHQhd -O features
     gdown --folder https://drive.google.com/drive/folders/1-R_gBONGDNdeJnXtYqYPXPzlB8-GAUAG -O graph
     ```

### Expected Directory Structure

```text
01_high_entropy_data_processing/
├── data/
│   ├── roxford/
│   │   ├── gnd_roxford5k.mat
│   │   └── gnd_roxford5k.pkl
│   └── rparis/
│       ├── gnd_rparis6k.mat
│       └── gnd_rparis6k.pkl
├── features/                       # Precomputed DELG global features (not tracked in git)
│   └── roxford_np_delg_features/
│       ├── a_global_vecs.npy
│       └── a_global_qvecs.npy
├── graph/                          # Precomputed matching graphs (not tracked in git)
│   └── delg/
│       └── roxford/
│           └── 0301/
│               ├── Inlier_Loc.npy
│               ├── Inlier_Region.npy
│               └── Neighbors.npy
├── utils/
│   ├── dataset.py
│   ├── evaluate.py
│   ├── image_reranking.py
│   └── retrieval_component.py
├── community_selection.py
├── dataset.py
├── hypergraph_propagation.py
├── offline_RANSAC.py
├── retrieval.py
├── run_1st_stage.sh
├── run_2nd_stage.sh
├── LICENSE
└── README.md
```

---

## 3. Running Evaluation

### Phase 1 — Year 1 Certification (`run_1st_stage.sh`)
Runs baseline similarity-based retrieval without hypergraph propagation (`--HYPERGRAPH_PROPAGATION 0`):

```bash
bash run_1st_stage.sh
# Equivalent command:
python retrieval.py --HYPERGRAPH_PROPAGATION 0
```

### Phase 1 — Year 3 Certification (`run_2nd_stage.sh`)
Runs 1-hop hypergraph propagation and community selection (`--HYPERGRAPH_PROPAGATION 1 --HOP 1`):

```bash
bash run_2nd_stage.sh
# Equivalent command:
python retrieval.py --HYPERGRAPH_PROPAGATION 1 --HOP 1
```

### Benchmark Results (Phase 1 TTA Certifications)

| Milestone | Script | Dataset / Protocol | Metric | Target | Achieved |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Year 1 | `run_1st_stage.sh` | ROxford5k (`Hard`, 70 queries / 4,993 DB) | mAP | ≥ 55.0% | **55.59%** |
| Year 3 (Phase 1 Final) | `run_2nd_stage.sh` | ROxford5k (`Hard`, 70 queries / 4,993 DB) | mAP | ≥ 58.0% | **60.96%** |

---

## 4. Offline Pre-computing (Optional)

If you want to generate matching graphs on custom features using geometric verification (RANSAC):

```python
from offline_RANSAC import pre_match
pre_match(0, 100000, 2)
```

> **Note:** The geometric verification matching code and parameter settings are adapted from the open-source DELG implementation.

---

## 5. License

This project is released under the [MIT License](LICENSE).
