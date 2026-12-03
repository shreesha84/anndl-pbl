# Deepfake Image Detection — Empirical Study (Track A)

**Course Project:** Artificial Neural Networks and Deep Learning  
**Target Environment:** Google Colab GPU (CPU/T4 for data prep & EDA; L4 / A100 for training)  
**Specification:** [deepfake_image_detection_implementation_plan_agent_ready.md](deepfake_image_detection_implementation_plan_agent_ready.md)

## Quick Start (Google Colab)
1. Add `HF_TOKEN`, `KAGGLE_API_TOKEN`, and `GITHUB_TOKEN` (read-only access to this private repo) in **Colab Secrets** (left sidebar → 🔑 Secrets, toggle **Notebook access** ON for each).
2. Open `notebooks/01_step1_download_eda_e0.ipynb` in Colab (CPU or T4 runtime is sufficient for Step 1).
3. Run all cells — the notebook mounts Google Drive, downloads `OpenRL/DeepFakeFace` (pinned SHA) onto Colab's local SSD (`/content/dff_raw`), performs Forensic EDA, runs the **E0 Metadata-Only Shortcut Baseline** (Logistic Regression + LightGBM), and persists all outputs to `/content/drive/MyDrive/deepfake_project/`.

## Project Layout
* `configs/track_a.yaml` — Pinned dataset revisions, paths, seeds, imbalance policy, and experiment hyperparameters.
* `src/config.py` — Unified config & secret loader (Colab Secrets → Drive `.env` → Local `.env`).
* `src/persistence.py` — Google Drive mount & artifact sync helper.
* `src/data/download.py` — Pinned Hugging Face & Kaggle dataset downloaders + safe DFF unzipper.
* `src/data/eda_e0.py` — Forensic image inventory + E0 Metadata-Only Shortcut Audit.
* `notebooks/` — Modular Colab notebooks per pipeline stage.
* `tests/` — Automated verification tests.
