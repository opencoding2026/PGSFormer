"""Utility modules for PGSFormer.

包含两部分：
1. DDSA-lite：共享一次全局 attention 的方向增强模块
2. PEM 原型证据解码模块
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. DDSA-lite 模块
# =========================================================
class DiagonalDepthwiseConv(nn.Module):
    """
    对角方向 depthwise conv，仅保留对角响应。
    通过外部 padding 保持输出尺寸不变。
    """
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, 1, 3, 3))
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        mask = torch.tensor([
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
        ], dtype=torch.float32)
        self.register_buffer('mask', mask.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight * self.mask
        return F.conv2d(x, weight, bias=None, stride=1, padding=0, groups=x.shape[1])


class DirectionalValueTransform(nn.Module):
    """
    只对 V 分支施加方向卷积。
    全局 QK 相关性只计算一次，从而显著降低 DDSA 的冗余开销。
    """
    def __init__(self, dim: int, kernel_size: int = 7, direction: str = 'h'):
        super().__init__()
        self.direction = direction
        if direction == 'h':
            self.pad = (kernel_size // 2, kernel_size // 2, 0, 0)
            self.dir_conv = nn.Conv2d(dim, dim, (1, kernel_size), padding=0, groups=dim, bias=False)
        elif direction == 'v':
            self.pad = (0, 0, kernel_size // 2, kernel_size // 2)
            self.dir_conv = nn.Conv2d(dim, dim, (kernel_size, 1), padding=0, groups=dim, bias=False)
        elif direction == 'd':
            self.pad = (1, 1, 1, 1)
            self.dir_conv = DiagonalDepthwiseConv(dim)
        else:
            raise ValueError(f'Unsupported direction: {direction}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, self.pad, mode='replicate')
        return self.dir_conv(x)


class DDSA_Attention(nn.Module):
    """
    DDSA-lite / Shared-Attention DDSA.
    核心改动：
    1) 共享一次 Q/K/V 投影与一次 attention map；
    2) 方向建模仅施加在 V 路径；
    3) 引入 isotropic 保底分支，避免方向偏置过强时损伤原始上下文建模；
    4) 用样本自适应 gate 替代原始 3 个全局静态权重。
    """
    def __init__(self, dim: int, num_heads: int = 8, drop: float = 0.0, attn_drop: float = 0.0):
        super().__init__()
        assert num_heads > 0, 'num_heads must be positive'
        assert dim % num_heads == 0, 'dim must be divisible by num_heads'

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)

        self.value_h = DirectionalValueTransform(dim, kernel_size=7, direction='h')
        self.value_v = DirectionalValueTransform(dim, kernel_size=7, direction='v')
        self.value_d = DirectionalValueTransform(dim, kernel_size=3, direction='d')

        gate_hidden = max(dim // 4, 16)
        self.branch_gate = nn.Sequential(
            nn.Conv2d(dim, gate_hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(gate_hidden, 4, kernel_size=1, bias=True),
        )

        self.fusion = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.drop = nn.Dropout(drop)

    def _reshape_qkv(self, t: torch.Tensor) -> torch.Tensor:
        b, n, c = t.shape
        return t.reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def _apply_attention(self, attn: torch.Tensor, v_img: torch.Tensor) -> torch.Tensor:
        b, c, h, w = v_img.shape
        n = h * w
        v = v_img.reshape(b, c, n).transpose(1, 2)
        v = self._reshape_qkv(v)
        out = attn @ v
        out = out.transpose(1, 2).reshape(b, n, c)
        return out

    def forward(self, x: torch.Tensor, H: int, W: int):
        b, n, c = x.shape

        q = self._reshape_qkv(self.q(x))
        k = self._reshape_qkv(self.k(x))
        v = self.v(x)

        attn_prob = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        attn = self.attn_drop(attn_prob)

        v_img = v.transpose(1, 2).reshape(b, c, H, W)
        v_iso = v_img
        v_h = self.value_h(v_img)
        v_v = self.value_v(v_img)
        v_d = self.value_d(v_img)

        out_iso = self._apply_attention(attn, v_iso)
        out_h = self._apply_attention(attn, v_h)
        out_v = self._apply_attention(attn, v_v)
        out_d = self._apply_attention(attn, v_d)

        gate_logits = self.branch_gate(F.adaptive_avg_pool2d(v_img, 1)).view(b, 4)
        gate = F.softmax(gate_logits, dim=1).view(b, 4, 1, 1)

        dir_out = gate[:, 1] * out_h + gate[:, 2] * out_v + gate[:, 3] * out_d
        out = gate[:, 0] * out_iso + dir_out

        out = self.drop(self.fusion(out))
        return out


# =========================================================
# 2. PUD 模块
# =========================================================
class LRDU(nn.Module):
    def __init__(self, in_c, factor):
        super().__init__()
        self.up = nn.Sequential(
            nn.Conv2d(in_c, factor ** 2 // 2 * in_c, (1, 7), padding=(0, 3), groups=in_c),
            nn.Conv2d(factor ** 2 // 2 * in_c, factor ** 2 * in_c, (7, 1), padding=(3, 0), groups=in_c),
            nn.PixelShuffle(factor)
        )

    def forward(self, x):
        return self.up(x)


class UpConv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.up = LRDU(ch_in, 2)
        self.conv = nn.Conv2d(ch_in, ch_out, 3, 1, 1)

    def forward(self, x):
        return self.conv(self.up(x))


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class PrototypeGuidedUncertaintyEstimator(nn.Module):
    def __init__(
        self,
        dim,
        num_classes,
        tau=1.0,
        learn_tau=True,
        proto_norm=True,
        uncertainty_min=0.25,
        uncertainty_max=0.75,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.proto_norm = proto_norm
        self.uncertainty_min = uncertainty_min
        self.uncertainty_max = uncertainty_max

        self.proj = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, dim),
            GELU(),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.GroupNorm(8, dim)
        )

        self.head = nn.Conv2d(dim, num_classes, 1)
        nn.init.kaiming_normal_(self.head.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.head.bias, 0.0)

        self.proto = nn.Parameter(torch.randn(num_classes, dim))
        nn.init.kaiming_normal_(self.proto, mode='fan_out', nonlinearity='relu')
        if self.proto_norm:
            self.proto.data = F.normalize(self.proto.data, p=2, dim=1)

        if learn_tau:
            self.tau = nn.Parameter(torch.tensor(float(tau), dtype=torch.float32))
        else:
            self.register_buffer('tau', torch.tensor(float(tau), dtype=torch.float32))

        hidden = max(dim // 4, 16)
        self.mix_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1, bias=True),
        )
        # 让初始输出接近 0.5，尽量贴近原始强基线。
        nn.init.constant_(self.mix_gate[-1].weight, 0.0)
        nn.init.constant_(self.mix_gate[-1].bias, 0.0)

    def _cosine_similarity(self, x_flat, proto):
        x_norm = F.normalize(x_flat, p=2, dim=1)
        proto_norm = F.normalize(proto, p=2, dim=1) if self.proto_norm else proto
        return torch.matmul(x_norm, proto_norm.t())

    def forward(self, x, sz=None):
        x = self.proj(x)
        b, c, h, w = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, c)

        tau = self.tau.clamp(min=0.3, max=3.0)
        cos_sim = self._cosine_similarity(x_flat, self.proto)
        proto_prob_flat = F.softmax(cos_sim / tau, dim=1)
        proto_prob = proto_prob_flat.reshape(b, h, w, self.num_classes).permute(0, 3, 1, 2).contiguous()

        head_logits = self.head(x)
        head_prob = F.softmax(head_logits, dim=1)

        mix_lambda = torch.sigmoid(self.mix_gate(x))
        fusion_prob = mix_lambda * head_prob + (1.0 - mix_lambda) * proto_prob

        max_prob = fusion_prob.max(dim=1, keepdim=True).values
        uncertainty = 1.0 - max_prob
        uncertainty = self.uncertainty_min + (self.uncertainty_max - self.uncertainty_min) * uncertainty
        uncertainty = uncertainty.clamp(self.uncertainty_min, self.uncertainty_max)

        return uncertainty


class PrototypeGuidedUncertaintyDecoder(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.up = UpConv(128, 64)
        self.p_l = PrototypeGuidedUncertaintyEstimator(64, num_classes)
        self.p_h = PrototypeGuidedUncertaintyEstimator(64, num_classes)

        self.head = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, num_classes, kernel_size=4, stride=2, padding=1)
        )

    def forward(self, fh, fl, sz):
        fh_up = self.up(fh)
        ul = self.p_l(fl, sz)
        uh = self.p_h(fh_up, sz)

        fused_features = (1 - ul) * fl + (1 - uh) * fh_up
        final_logits = self.head(fused_features)

        return final_logits




# =========================================================
# 3. CR-PRLE 可靠性估计模块
# =========================================================
class ConstrainedPRLEReliability(nn.Module):
    """
    Constrained Reliability Estimator for PRLE.

    这不是自由 ScoreNet，而是“受约束的可学习可靠性融合”：
    1) 每个 reliability signal 先作为可解释证据输入；
    2) 融合系数由 softmax(theta) 产生，天然满足非负且和为 1；
    3) 自适应阈值 tau 来自 detached teacher reliability，不再手写 score floor；
    4) temperature 由 softplus 约束为正，避免分数无限放大；

    输入 signals 约定为 [B, M, H, W]，每个信号已归一化到 [0, 1]。
    默认 M=6：confidence, margin, inverse entropy, local support,
    geometric consistency, boundary adherence。
    """

    def __init__(self, num_signals: int = 6, init_temperature: float = 0.18):
        super().__init__()
        self.num_signals = int(num_signals)
        self.logit_alpha = nn.Parameter(torch.zeros(self.num_signals, dtype=torch.float32))
        init_temperature = max(float(init_temperature), 1e-3)
        # softplus(raw_temperature) ~= init_temperature
        raw = math.log(math.exp(init_temperature) - 1.0)
        self.raw_temperature = nn.Parameter(torch.tensor(raw, dtype=torch.float32))

    def forward(self, signals: torch.Tensor):
        """
        Args:
            signals: [B, M, H, W], normalized reliability evidence in [0, 1].

        Returns:
            reliability: [B, 1, H, W]
            teacher: [B, 1, H, W], detached coefficient-free teacher
            info: dict with alpha, base_score, tau, temperature
        """
        if signals.dim() != 4:
            raise ValueError(f'signals must be 4D [B, M, H, W], got {tuple(signals.shape)}')
        if signals.size(1) != self.num_signals:
            raise ValueError(f'Expected {self.num_signals} signals, got {signals.size(1)}')

        signals = signals.clamp(0.0, 1.0)
        alpha = torch.softmax(self.logit_alpha, dim=0)
        base_score = (signals * alpha.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)

        # Coefficient-free teacher: a candidate is reliable only when all evidence is reasonably supportive.
        # amin 不引入任何手写融合系数，且更适合点监督下的保守伪标签策略。
        teacher = signals.amin(dim=1, keepdim=True).detach()
        tau = teacher.mean(dim=(1, 2, 3), keepdim=True).detach()
        temperature = F.softplus(self.raw_temperature).clamp(min=0.03, max=1.0)
        reliability = torch.sigmoid((base_score - tau) / temperature).clamp(0.0, 1.0)

        info = {
            'alpha': alpha,
            'base_score': base_score,
            'teacher': teacher,
            'tau': tau,
            'temperature': temperature,
        }
        return reliability, teacher, info


# Backward-compatible aliases.
# Paper-facing names:
#   PUE: Prototype-guided Uncertainty Estimator
#   PUD: Prototype-guided Uncertainty Decoder
# Previous class names are kept as aliases to avoid breaking older scripts.
PrototypicalEvidentialModule = PrototypeGuidedUncertaintyEstimator
PrototypicalEvidentialDecoder = PrototypeGuidedUncertaintyDecoder

