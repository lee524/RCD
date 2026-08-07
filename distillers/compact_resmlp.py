"""
Compact SameDepth projector helpers for ResMLP-S12 students.

Paper Compact RCD (recommended):
  - NOT a new external module attached to the student.
  - Compresses the *internal* hidden dimension of existing RCD stage projectors.
  - Original RCD (token/MLP student, e.g. ResMLP-S12): PatchMerging/Block use
    embed_dim * 2 (= 768 for ResMLP-S12).
  - Compact SameDepth: use adapter_dim (= 384 by default) while keeping the same
    per-stage ViT Block depths: max(4 - stage, 1) => 3/2/1/1.
  - Final Linear still maps to teacher pre-classifier dimension (e.g. 768).
  - Final ``rcd_projector`` is unchanged.
  - Inference uses the student backbone only (zero distillation overhead).

Enable only when:
  - CLI ``--rcd-resmlp-compact true`` (default True), AND
  - student architecture is ResMLP-S12 / ``resmlp_12_224``.

Other students (ResNet18, MobileNetV2, DeiT-T, Swin-N/P, ...) keep original RCD.
"""
from __future__ import annotations

from typing import Any, Optional


RESMLP_ARCH_KEYS = (
    "resmlp_12_224",
    "resmlp",
)


def original_stage_block_depth(stage: int) -> int:
    """Match distillers/rcd.py: block_depth = max(4 - stage, 1) => 3/2/1/1."""
    return max(4 - stage, 1)


def student_architecture_name(student: Any) -> str:
    if hasattr(student, "default_cfg") and isinstance(student.default_cfg, dict):
        arch = student.default_cfg.get("architecture") or student.default_cfg.get("architecture", "")
        if arch:
            return str(arch).lower()
    if hasattr(student, "pretrained_cfg") and isinstance(student.pretrained_cfg, dict):
        arch = student.pretrained_cfg.get("architecture", "")
        if arch:
            return str(arch).lower()
    return type(student).__name__.lower()


def is_resmlp_student(student: Any, model_name: Optional[str] = None) -> bool:
    """True iff the student is ResMLP-S12 (resmlp_12_224) or clearly a ResMLP variant."""
    candidates = []
    if model_name:
        candidates.append(str(model_name).lower())
    candidates.append(student_architecture_name(student))
    for c in candidates:
        if not c:
            continue
        if "resmlp_12" in c or c == "resmlp_12_224":
            return True
        # Accept generic resmlp_* names used by timm
        if c.startswith("resmlp") or "/resmlp" in c:
            return True
    return False


def should_use_resmlp_compact(args: Any, student: Any) -> bool:
    """
    Compact is ON only when the flag is true AND the student is ResMLP.
    Default flag is True, but non-ResMLP students never enter Compact.
    """
    flag = getattr(args, "rcd_resmlp_compact", True)
    if isinstance(flag, str):
        flag = flag.lower() in ("1", "true", "yes", "y", "on")
    if not flag:
        return False
    model_name = getattr(args, "model", None)
    return is_resmlp_student(student, model_name=model_name)


def get_adapter_dim(args: Any, default: int = 384) -> int:
    dim = getattr(args, "rcd_adapter_dim", default)
    try:
        dim = int(dim)
    except (TypeError, ValueError):
        dim = default
    return dim if dim > 0 else default
