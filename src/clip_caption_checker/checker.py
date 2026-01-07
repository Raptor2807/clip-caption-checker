from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import torch
from PIL import Image
from sentence_transformers import SentenceTransformer, util

Label = Literal["relevant", "borderline", "irrelevant"]


@dataclass
class CheckResult:
    label: Label
    score: float
    threshold_relevant: float
    threshold_borderline: float

#Decide device: GPU if available, else CPU
def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class ClipCaptionChecker:
    """
    Checks whether a caption is relevant to an image using CLIP cosine similarity.
    """

    def __init__(
        self,#Load CLIP model
        model_name: str = "sentence-transformers/clip-ViT-B-32",
        device: Optional[str] = None,
        threshold_relevant: float = 0.30,
        threshold_borderline: float = 0.22,
    ) -> None:
        self.device = device or pick_device()
        self.model = SentenceTransformer(model_name, device=self.device)

        if threshold_borderline > threshold_relevant:
            raise ValueError("threshold_borderline must be <= threshold_relevant")

        self.threshold_relevant = float(threshold_relevant)
        self.threshold_borderline = float(threshold_borderline)

    def check(self, image_path: str, caption: str) -> CheckResult:
        # Better error message for missing/invalid file paths
        p = Path(image_path)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {p.resolve()}")

        # Load image
        img = Image.open(p).convert("RGB")

        # Encode image + text in same embedding space
        img_emb = self.model.encode(img, convert_to_tensor=True)
        txt_emb = self.model.encode(caption, convert_to_tensor=True)

        # Cosine similarity
        score = float(util.cos_sim(img_emb, txt_emb)[0][0])

        # Label based on thresholds
        if score >= self.threshold_relevant:
            label: Label = "relevant"
        elif score >= self.threshold_borderline:
            label = "borderline"
        else:
            label = "irrelevant"

        return CheckResult(
            label=label,
            score=score,
            threshold_relevant=self.threshold_relevant,
            threshold_borderline=self.threshold_borderline,
        )
