# 🌱 CSIRO Image2Biomass — A Ratio‑Aware Vision Pipeline for Biomass Estimation



<p align="center">
  <b>From raw pasture images ➜ accurate biomass estimates</b><br/>
  
</p>

---

## 🏆 Results at a Glance

| Metric | Value |
|------|------|
| **Weighted R²** | **0.66** |
| **Backbone** | DINOv3 ViT‑L/16 |
| **Approach** | Hybrid Vision + Classical ML |

> Achieved with **no external data**, strong cross‑validation hygiene, and explicit domain reasoning.

---

## 📌 Problem Overview

Estimating pasture biomass from RGB images is deceptively hard.

Each image represents a **large grassland plot** captured under varying:
- Lighting conditions
- Grass species mixtures
- Geographic regions (Australian states)
- Sampling dates

The task is to predict **five correlated biomass targets (grams):**
- Dry Green Biomass
- Dry Dead Biomass
- Dry Clover Biomass
- Green Dry Matter (GDM)
- Total Dry Biomass

<p align="center">
  <img src="assets\problem.png" width="700" />
</p>

### Why this is challenging
- 📉 Very small labeled dataset (~350 images)
- 🔗 Targets are *strongly correlated*
- 🌍 Severe geographic bias (e.g. Western Australia ≈ no dead biomass)
- 🌾 Signal is **texture‑based**, not object‑based

---

## 🧠 Core Insight (High‑Level Idea)

Instead of predicting all targets directly, the problem is decomposed into:

> **“How much biomass is there?”**  
> **“How is that biomass composed?”**

This leads to a **ratio‑aware modeling strategy**:

- Predict **total biomass** (absolute magnitude)
- Predict **biomass ratios** (relative composition)
- Reconstruct final targets using physical constraints

This separation dramatically improves stability and generalization.

---

## 🏗️ System Architecture

<p align="center">
  <img src="assets\architecture.png" width="850" />
</p>

### 1️⃣ Vision Feature Extraction (DINOv3)

- Backbone: **DINOv3 ViT‑L/16 (self‑supervised)**
- Why DINOv3?
  - Works exceptionally well with *limited labels*
  - Captures fine‑grained textures (ideal for grass)

#### Aspect‑Ratio Preserving Tiling
Pasture images have ~2:1 aspect ratio.

Instead of aggressive resizing:
- Split each image into **Left + Right tiles**
- Each tile processed independently
- Features concatenated → preserves spatial context

<p align="center">
  <img src="assets\tiling.jpg" width="700" />
</p>

#### Patch Token Pooling (Important Detail)
- ❌ CLS token **not used**
- ✅ Mean pooling over patch tokens

Why?
- CLS is unstable for dense regression
- Patch averaging gives smoother, spatially robust features

---

### 2️⃣ Hybrid Modeling Strategy

This project intentionally avoids end‑to‑end deep regression.

Instead, it uses the **right model for each sub‑problem**:

| Sub‑Task | Model | Reason |
|-------|------|------|
| Total Biomass | LightGBM | Non‑linear magnitude modeling |
| Biomass Ratios | Ridge Regression | Smooth, bounded, low‑variance |
| State Detection | Logistic Regression | Simple geographic prior |

This hybrid approach:
- Reduces overfitting
- Improves interpretability
- Performs better with small data

---

### 3️⃣ Ratio‑Aware Reconstruction

Predicted outputs:
- `Total Biomass`
- `Dead / Green / Clover Ratios`

Reconstruction:
```text
Component = Total × Normalized Ratio
```

#### Physical Constraints Applied
- Ratios clipped to [0, 1]
- Ratios re‑normalized to sum to 1
- Ensures **mass conservation**

---

### 4️⃣ Geographic Prior (Western Australia Fix)

Domain insight from EDA:
> Western Australia samples almost always have **zero dead biomass**.

Solution:
- Train a lightweight classifier to detect WA samples
- If probability > 0.8 → force Dead Biomass = 0

<p align="center">
  <img src="assets\WA_fix.png" width="650" />
</p>

This is a **controlled, explainable domain constraint**, not a blind hack.

---

## 🔁 Cross‑Validation & Reproducibility

- **StratifiedGroupKFold**
  - Stratified by State
  - Grouped by Sampling Date
- Prevents temporal leakage
- Deterministic seeding
- Offline pretrained weights

This setup mirrors real‑world deployment scenarios.

---

## 📁 Code Structure (Readable by Design)

```
src/
├── data_and_config.py        # dataset, tiling, transforms
├── feature_extraction.py     # DINOv3 feature pooling
└── train_and_predict.py      # CV, models, reconstruction
```



---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python src/main.py
```

(Pretrained DINOv3 weights must be downloaded separately.)

---

## 📊 Final Takeaways

✔ Self‑supervised features shine with limited data  
✔ Ratio learning stabilizes multi‑target regression  
✔ Hybrid ML often beats end‑to‑end deep learning  
✔ Domain knowledge matters — when applied carefully

---

## 💡Summary

> Built a ratio‑aware biomass estimation system using DINOv3 self‑supervised vision features and physics‑inspired constraints, achieving **0.66 weighted R² (top 12%)** in a CSIRO Image2Biomass challenge.

---


