<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:7F00FF,50:E100FF,100:FF4D8D&height=190&section=header&text=ColonAI&fontSize=62&fontColor=ffffff&fontAlignY=36&desc=Colon%20Cancer%20Detection%20from%20Whole-Slide%20Images&descSize=18&descAlignY=58" alt="ColonAI banner" />
</p>

<p align="center">
  <b>Weakly supervised tumor vs normal classification of histopathology slides using attention-based Multiple Instance Learning (CLAM)</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Model-CLAM--SB-8A2BE2?style=flat-square" alt="CLAM-SB" />
  <img src="https://img.shields.io/badge/Backbone-ResNet--50-0A9396?style=flat-square" alt="ResNet-50" />
  <img src="https://img.shields.io/badge/Dataset-TCGA--COAD%20%2F%20READ-005F73?style=flat-square" alt="TCGA" />
  <img src="https://img.shields.io/badge/Validation-5--Fold%20CV-EE9B00?style=flat-square" alt="5-fold CV" />
</p>

---

## Overview

A whole-slide image (WSI) is gigapixel-sized but carries only one slide-level label: **tumor** or **normal**. ColonAI treats each slide as a *bag* of tissue patches and learns which patches matter using attention-based multiple instance learning. For every slide it returns:

- a **tumor probability** with a 95 % confidence interval across fold models
- an **attention heatmap** showing which regions drove the decision
- a downloadable **PDF diagnostic-style report**

> [!WARNING]
> Research and educational project only. Not a medical device and not intended for clinical diagnosis.

---

## Pipeline

```mermaid
flowchart LR
    A[Whole-slide image<br/>.svs] --> B[Patch extraction<br/>256 x 256 + tissue filter]
    B --> C[Feature extraction<br/>ResNet-50 to 2048-d]
    C --> D[CLAM-SB<br/>attention + top-k pooling]
    D --> E[Tumor probability]
    D --> F[Attention heatmap]
    E --> G[Streamlit app<br/>+ PDF report]
    F --> G

    classDef input fill:#7F00FF,stroke:#4B0082,color:#ffffff
    classDef prep fill:#0A9396,stroke:#005F73,color:#ffffff
    classDef model fill:#E100FF,stroke:#8A00A0,color:#ffffff
    classDef out fill:#EE9B00,stroke:#CA6702,color:#ffffff
    classDef app fill:#FF4D8D,stroke:#C9184A,color:#ffffff

    class A input
    class B,C prep
    class D model
    class E,F out
    class G app
```

| Stage | Script | What it does |
| :--- | :--- | :--- |
| **1. Patch extraction** | `extract_patches.py` | Cuts 256 x 256 patches at level 0 with OpenSlide, drops patches with more than 80 % background, saves patch coordinates |
| **2. Labelling** | `gen_labels.py` | Reads labels from TCGA barcodes: sample code `01` = tumor, `11` = normal |
| **3. Feature extraction** | `extract_features.py` | ImageNet ResNet-50 with the final layer removed gives a 2048-d vector per patch, stored with coordinates in `.pt` files |
| **4. Training** | `train_clam_5fold.py` | Stratified 5-fold CV, early stopping, weighted BCE loss, F1-tuned threshold |
| **5. Ensemble** | `ensemble_clam_5fold.py` | Combines the five fold models |
| **6. Inference** | `pipeline.py` | Single or ensemble inference, confidence interval, heatmaps |
| **7. Web app** | `app.py` | Streamlit interface with heatmaps and PDF report download |

---

## Model Architecture

```mermaid
flowchart TB
    X[Patch features<br/>N x 2048] --> L1[Linear 2048 to 512]
    L1 --> T[Tanh + Dropout 0.25]
    T --> L2[Linear 512 to 1]
    L2 --> S[Softmax attention]
    S --> K[Top-k pooling<br/>top 10 % of patches]
    X --> K
    K --> M[Slide embedding<br/>2048-d]
    M --> CL[Linear classifier]
    CL --> P[Tumor logit]

    classDef feat fill:#005F73,stroke:#001219,color:#ffffff
    classDef attn fill:#8A2BE2,stroke:#4B0082,color:#ffffff
    classDef pool fill:#E100FF,stroke:#8A00A0,color:#ffffff
    classDef head fill:#FF4D8D,stroke:#C9184A,color:#ffffff

    class X feat
    class L1,T,L2,S attn
    class K,M pool
    class CL,P head
```

---

## Results

5-fold cross-validation on a balanced set of **46 TCGA-COAD / READ slides** (23 tumor, 23 normal):

<p align="center">
  <img src="https://img.shields.io/badge/AUROC-0.932-7F00FF?style=for-the-badge" alt="AUROC" />
  <img src="https://img.shields.io/badge/Sensitivity-0.818-E100FF?style=for-the-badge" alt="Sensitivity" />
  <img src="https://img.shields.io/badge/Specificity-0.957-FF4D8D?style=for-the-badge" alt="Specificity" />
  <img src="https://img.shields.io/badge/Threshold-0.276-0A9396?style=for-the-badge" alt="Threshold" />
</p>

| Metric | Value |
| :--- | :---: |
| AUROC (mean over folds) | **0.932** |
| Sensitivity | **0.818** |
| Specificity | **0.957** |
| Decision threshold | **0.276** |

`predictions.csv` contains slide-level probabilities and predictions for 79 slides.

---

## Repository Structure

```
mil_colon/
├── src/
│   ├── extract_patches.py       # WSI to tissue patches + coords
│   ├── gen_labels.py            # labels.csv from TCGA barcodes
│   ├── extract_features.py      # patches to ResNet-50 features
│   ├── clam_model.py            # CLAM-SB model
│   ├── train_clam_5fold.py      # 5-fold training
│   ├── ensemble_clam_5fold.py   # fold ensemble evaluation
│   ├── pipeline.py              # inference, confidence, heatmaps
│   ├── heatmap_utils.py         # attention grids, overlays, ROC
│   ├── report_generator.py      # PDF report (ReportLab)
│   ├── app.py                   # Streamlit app
│   └── check_features.py, inspect_data.py, test*.py
├── predictions.csv
├── requirements.txt
└── README.md
```

> [!NOTE]
> Slides, patches, feature files and model weights are not included because of their size.

---

## Getting Started

**1. Install dependencies**

```bash
pip install -r requirements.txt
pip install streamlit reportlab
```

**2. Get the data**

Download diagnostic slides (`.svs`) for TCGA-COAD / TCGA-READ from the GDC Data Portal into `data/wsi/`.

**3. Run the pipeline** (from the repository root)

```bash
python src/extract_patches.py
python src/extract_features.py
python src/gen_labels.py
python src/train_clam_5fold.py
```

**4. Run inference on one slide**

```bash
python src/pipeline.py --slide data/features/<slide_id>.pt --ensemble
```

**5. Launch the web app**

```bash
cd src
streamlit run app.py
```

> [!TIP]
> A CUDA GPU is strongly recommended for feature extraction.

---

## Known Limitations

| Limitation | Impact |
| :--- | :--- |
| Small training set (46 slides) | Results need validation on a larger, external cohort |
| Labels from TCGA sample type | No pathologist region annotations |
| ImageNet features | Not specific to pathology |
| No stain normalisation | Colour variation between labs can affect predictions |

## Future Work

- [ ] Pathology foundation-model features (UNI, CTransPath)
- [ ] Stain normalisation
- [ ] Multi-class subtyping
- [ ] External validation cohort
- [ ] Patch-level evaluation against annotated tumor regions

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:FF4D8D,50:E100FF,100:7F00FF&height=110&section=footer" alt="footer" />
</p>
