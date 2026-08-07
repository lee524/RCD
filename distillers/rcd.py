import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.vision_transformer import Block
from ._base import BaseDistiller
from .registry import register_distiller
from .utils import (
    GAP1d, get_module_dict, init_weights, is_cnn_model, PatchMerging,
    SepConv, set_module_dict, TokenFilter,
)
from .compact_resmlp import (
    get_adapter_dim,
    original_stage_block_depth,
    should_use_resmlp_compact,
)


class PatchMergerWithCLS(nn.Module):
    def __init__(self, token_num, merger, in_dim, out_dim):
        super().__init__()
        self.token_num = token_num
        self.merger = merger
        if in_dim != out_dim:
            self.cls_proj = nn.Linear(in_dim, out_dim)
        else:
            self.cls_proj = nn.Identity()

    def forward(self, x):
        if self.token_num > 0:
            cls_tokens = x[:, :self.token_num, :]
            patch_tokens = x[:, self.token_num:, :]
            patch_tokens = self.merger(patch_tokens)
            cls_tokens = self.cls_proj(cls_tokens)
            return torch.cat([cls_tokens, patch_tokens], dim=1)
        else:
            return self.merger(x)


def Normalize(feat):
    return (feat - feat.mean(dim=0)) / (feat.std(dim=0, unbiased=False) + 1e-5)


class _SeqMeanPool(nn.Module):
    """Simple projector pooling: mean over tokens or spatial dims."""

    def forward(self, x):
        if x.dim() == 3:
            return x.mean(dim=1)
        if x.dim() == 4:
            return x.mean(dim=[-2, -1])
        return x


def rcd_final_loss(
    feats_stu, feats_tea, nu=0.005, topo_weight=0.0025, align_weight=1.0, use_norm=True,
):
    """Reciprocal Alignment + Topology Consistency.

    L_align = diagonal_term + nu * off_diagonal_term
    (implemented as elementwise square error, then scale off-diagonal by nu).
    """
    if use_norm:
        feats_stu_norm = Normalize(feats_stu)
        feats_tea_norm = Normalize(feats_tea)
    else:
        feats_stu_norm, feats_tea_norm = feats_stu, feats_tea
    B, D = feats_stu.shape
    rcc = torch.mm(feats_tea_norm.T, feats_stu_norm) / B
    idt = torch.eye(D, device=rcc.device)
    loss_align = (rcc - idt).pow(2)
    loss_align[(1 - idt).bool()] *= nu
    loss_align_sum = loss_align.sum()
    gram_stu = torch.mm(feats_stu_norm.T, feats_stu_norm) / B
    gram_tea = torch.mm(feats_tea_norm.T, feats_tea_norm) / B
    loss_topology = (gram_stu - gram_tea).pow(2).sum()
    return align_weight * loss_align_sum + topo_weight * loss_topology


@register_distiller
class RCD(BaseDistiller):
    requires_feat = True

    def __init__(self, student, teacher, criterion, args, **kwargs):
        super(RCD, self).__init__(student, teacher, criterion, args)

        self.kd_T = getattr(args, 'kd_T', 2.0)
        self.kd_loss_weight = getattr(args, 'kd_loss_weight', 1.0)
        self.rcd_proj_type = getattr(args, 'rcd_proj_type', 'adaptive')
        self.rcd_use_norm = bool(getattr(args, 'rcd_use_norm', True))
        self.rcd_topo_weight = float(getattr(args, 'rcd_topo_weight', 0.0025))
        self.rcd_align_weight = float(getattr(args, 'rcd_align_weight', 1.0))

        print(f"[RCD+KL] KL Distillation Enabled. T={self.kd_T}, Weight={self.kd_loss_weight}")
        print(
            f"[RCD-Config] proj_type={self.rcd_proj_type}, use_norm={self.rcd_use_norm}, "
            f"align_weight={self.rcd_align_weight}, topo_weight={self.rcd_topo_weight}, "
            f"rcd_nu={getattr(args, 'rcd_nu', 0.01)}, rcd_inter_weight={getattr(args, 'rcd_inter_weight', 1.0)}, "
            f"rcd_stages={list(getattr(args, 'rcd_stages', [1, 2, 3, 4]))}, "
            f"inter_scale={getattr(args, 'rcd_intermediate_scale', 0.025)}, "
            f"final_scale={getattr(args, 'rcd_final_scale', 0.1)}"
        )

        self.rcd_stage = -1
        _, self.teacher_final_dim = self.teacher.stage_info(self.rcd_stage)

        if isinstance(self.teacher_final_dim, tuple):
            if len(self.teacher_final_dim) == 2:
                self.teacher_final_dim = self.teacher_final_dim[1]
            elif len(self.teacher_final_dim) == 3:
                self.teacher_final_dim = self.teacher_final_dim[0]

        print(f"[RCD] Target Teacher Dim: {self.teacher_final_dim}")

        self.use_resmlp_compact = should_use_resmlp_compact(self.args, student)
        self.rcd_adapter_dim = get_adapter_dim(self.args, default=384) if self.use_resmlp_compact else None
        if self.use_resmlp_compact:
            print(
                f"[RCD-CompactSameDepth] ENABLED for ResMLP-S12 student: "
                f"adapter_dim={self.rcd_adapter_dim} "
                f"(internal projector width), block_depth=original "
                f"{[original_stage_block_depth(s) for s in getattr(self.args, 'rcd_stages', [1, 2, 3, 4])]}, "
                f"final_align_dim={self.teacher_final_dim}, rcd_projector=unchanged"
            )
        else:
            print(
                "[RCD-CompactSameDepth] DISABLED "
                "(non-ResMLP student and/or --rcd-resmlp-compact false)"
            )

        self.projector = nn.ModuleDict()

        is_cnn_student = is_cnn_model(student)
        arch_name = ''
        if hasattr(student, 'default_cfg') and 'architecture' in student.default_cfg:
            arch_name = student.default_cfg['architecture'].lower()
        if 'mobilenet' in arch_name or 'resnet' in arch_name:
            is_cnn_student = True

        print(f"[RCD] Student is CNN? {is_cnn_student}")

        for stage in self.args.rcd_stages:
            _, size_s = self.student.stage_info(stage)
            projector = self._build_stage_projector(is_cnn_student, size_s, stage)
            set_module_dict(self.projector, stage, projector)

        self.projector.apply(init_weights)

        self.rcd_gamma = int(getattr(args, 'rcd_gamma', 2))
        _, size_s_final = self.student.stage_info(self.rcd_stage)

        if self.rcd_proj_type == 'simple':
            self.rcd_projector = nn.Linear(size_s_final, self.teacher_final_dim, bias=False)
        else:
            self.rcd_projector = nn.Sequential(
                nn.Linear(size_s_final, size_s_final * self.rcd_gamma, bias=False),
                nn.BatchNorm1d(size_s_final * self.rcd_gamma),
                nn.GELU(),
                nn.Linear(size_s_final * self.rcd_gamma, self.teacher_final_dim, bias=False),
            )
        self.rcd_projector.apply(init_weights)

    def _build_stage_projector(self, is_cnn_student, size_s, stage):
        """Architecture-adaptive (default) or simple GAP/token-mean + linear projector."""
        if self.rcd_proj_type == 'simple':
            if is_cnn_student:
                in_chans, _, _ = size_s
                return nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(in_chans, self.teacher_final_dim),
                )
            _, embed_dim = size_s
            return nn.Sequential(
                _SeqMeanPool(),
                nn.Linear(embed_dim, self.teacher_final_dim),
            )

        if is_cnn_student:
            in_chans, _, _ = size_s
            if stage != 4:
                down_sample_blk_num = 4 - stage
                down_sample_blks = []
                for i in range(down_sample_blk_num):
                    if i == down_sample_blk_num - 1:
                        out_chans = max(self.teacher_final_dim, in_chans * 2)
                    else:
                        out_chans = in_chans * 2
                    down_sample_blks.append(SepConv(in_chans, out_chans))
                    in_chans *= 2
            else:
                down_sample_blks = [nn.Conv2d(in_chans, self.teacher_final_dim, 1, 1, 0)]
                out_chans = self.teacher_final_dim
            return nn.Sequential(
                *down_sample_blks,
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(out_chans, self.teacher_final_dim),
            )

        patch_num, embed_dim = size_s
        token_num = getattr(self.student, 'num_tokens', 0)
        if token_num == 0:
            approx_grid = int(patch_num ** 0.5)
            if approx_grid ** 2 != patch_num:
                token_num = patch_num - approx_grid ** 2
        patch_tokens = patch_num - token_num
        patch_grid = int(patch_tokens ** 0.5) if patch_tokens > 0 else 0
        final_patch_grid = 7
        merge_num = max(int(np.log2(patch_grid / final_patch_grid)), 0) if patch_grid > 0 else 0
        merger_modules = []
        curr_dim_iter = embed_dim
        merger_out_dim = embed_dim

        use_compact = bool(getattr(self, "use_resmlp_compact", False))
        adapter_dim = getattr(self, "rcd_adapter_dim", None)
        for i in range(merge_num):
            if use_compact and adapter_dim is not None:
                next_dim = int(adapter_dim)
            else:
                next_dim = embed_dim * 2
            merger_modules.append(
                PatchMerging(
                    input_resolution=(patch_grid // 2 ** i, patch_grid // 2 ** i),
                    dim=curr_dim_iter, out_dim=next_dim, act_layer=nn.GELU,
                )
            )
            curr_dim_iter = next_dim
            merger_out_dim = next_dim
        patch_merger_seq = nn.Sequential(*merger_modules) if merger_modules else nn.Identity()
        if merge_num > 0:
            merger_wrapper = PatchMergerWithCLS(
                token_num=token_num, merger=patch_merger_seq,
                in_dim=embed_dim, out_dim=merger_out_dim,
            )
            curr_dim = merger_out_dim
        else:
            merger_wrapper = nn.Identity()
            curr_dim = embed_dim

        block_depth = original_stage_block_depth(stage)
        blocks = nn.Sequential(
            *[Block(dim=curr_dim, num_heads=4, mlp_ratio=4., qkv_bias=True) for _ in range(block_depth)]
        ) if block_depth > 0 else nn.Identity()
        if token_num > 0:
            get_feature = nn.Sequential(TokenFilter(token_num, remove_mode=False), nn.Flatten())
            proj_in_dim = curr_dim * token_num
        else:
            get_feature = GAP1d()
            proj_in_dim = curr_dim

        return nn.Sequential(merger_wrapper, blocks, get_feature, nn.Linear(proj_in_dim, self.teacher_final_dim))

    def forward(self, image, label, *args, **kwargs):
        with torch.no_grad():
            self.teacher.eval()
            logits_teacher, feat_teacher = self.teacher(image, requires_feat=True)
            feat_t_target = feat_teacher[self.rcd_stage]

        logits_student, feat_student = self.student(image, requires_feat=True)

        T = self.kd_T
        p_s = F.log_softmax(logits_student / T, dim=1)
        p_t = F.softmax(logits_teacher / T, dim=1)
        loss_kd = F.kl_div(p_s, p_t, reduction='batchmean') * (T * T)
        loss_kd_weighted = self.kd_loss_weight * loss_kd * 3.0

        intermediate_losses = []
        for stage in self.args.rcd_stages:
            idx_s, _ = self.student.stage_info(stage)
            feat_s = feat_student[idx_s]
            feat_s_proj = get_module_dict(self.projector, stage)(feat_s)
            loss_stage = rcd_final_loss(
                feat_s_proj, feat_t_target, nu=getattr(self.args, 'rcd_nu', 0.01),
                topo_weight=self.rcd_topo_weight, align_weight=self.rcd_align_weight,
                use_norm=self.rcd_use_norm,
            )
            intermediate_losses.append(loss_stage)

        loss_intermediate_rcd = (
            getattr(self.args, 'rcd_inter_weight', 1.0) * sum(intermediate_losses)
            * getattr(self.args, 'rcd_intermediate_scale', 0.025)
        )

        feat_s_final = feat_student[self.rcd_stage]
        if feat_s_final.dim() == 4:
            feat_s_final = feat_s_final.mean(dim=[-2, -1])
        elif feat_s_final.dim() == 3:
            feat_s_final = feat_s_final.mean(dim=1)

        feat_s_final_proj = self.rcd_projector(feat_s_final)
        loss_final_rcd = getattr(self.args, 'rcd_final_scale', 0.1) * rcd_final_loss(
            feat_s_final_proj, feat_t_target, nu=getattr(self.args, 'rcd_nu', 0.01),
            topo_weight=self.rcd_topo_weight, align_weight=self.rcd_align_weight,
            use_norm=self.rcd_use_norm,
        )

        loss_gt = self.args.gt_loss_weight * self.criterion(logits_student, label)

        losses_dict = {
            "loss_gt": loss_gt,
            "loss_kd": loss_kd_weighted,
            "loss_inter_rcd": loss_intermediate_rcd,
            "loss_final_rcd": loss_final_rcd,
        }
        return logits_student, losses_dict
