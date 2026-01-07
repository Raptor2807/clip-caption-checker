# CLIP Caption Checker

Local tool to check if a caption is relevant to an image using CLIP cosine similarity.

## Install (from repo root)
```powershell
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .


# CLIP Caption Checker

A local, GPU-accelerated tool to evaluate whether a textual caption is **semantically relevant** to an image using CLIP image–text similarity.

This project is intentionally built as a **clean, practical multimodal baseline** rather than a black-box AI demo. It is suitable for tasks such as caption validation, dataset cleaning, content moderation checks, and exploratory multimodal experiments.

The tool runs **fully locally** after the initial model download and supports both **single-image evaluation** and **batch CSV processing**.

---

## What problem does this solve?

In many real-world datasets and content pipelines, captions or hashtags often drift away from what is actually visible in the image. This project answers a simple but important question:

> *Does this caption actually describe what is visible in the image?*

The output is both:
- **quantitative** (a similarity score), and
- **interpretable** (a discrete relevance label).

---

## High-level approach

The project uses **CLIP (Contrastive Language–Image Pretraining)** to embed images and text into the **same semantic vector space**.

At a high level:

image ──▶ CLIP image encoder ─┐
├─ cosine similarity ─▶ score ─▶ label
caption ─▶ CLIP text encoder ─┘


If the image and caption refer to similar concepts, their embeddings will be close (high cosine similarity). Otherwise, they will be far apart.

---

## Labels and thresholds

Similarity scores are mapped to labels using explicit, configurable thresholds:

| Label        | Meaning                                                                 |
|-------------|-------------------------------------------------------------------------|
| relevant    | Caption strongly matches the visual content                              |
| borderline  | Caption is weakly related, generic, or partially aligned                 |
| irrelevant  | Caption does not describe what is visible                                |

Default thresholds (empirically reasonable starting points):

- **relevant**: score ≥ `0.30`
- **borderline**: `0.22 ≤ score < 0.30`
- **irrelevant**: score < `0.22`

These are intentionally exposed and meant to be calibrated for your data.

---
