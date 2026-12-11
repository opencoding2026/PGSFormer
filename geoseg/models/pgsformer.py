# SMT-derived encoder components: see third_party/SMT_LICENSE.txt.
# PGSFormer encoder, feature fusion neck and uncertainty decoder.

import torch
import torch.nn as nn

from .utils import DDSA_Attention, PrototypeGuidedUncertaintyDecoder, UpConv, ConstrainedPRLEReliability


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor = random_tensor.floor()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


try:
    from huggingface_hub import PyTorchModelHubMixin
except Exception:
    class PyTorchModelHubMixin:
        pass


# =========================================================
# 1. 基础组件模块
# =========================================================
class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).reshape(B, C, H, W)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.act(x + self.dwconv(x, H, W))
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class LegacyAttention(nn.Module):
    def __init__(self, dim, ca_num_heads=4, sa_num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0, ca_attention=1, expand_ratio=2):
        super().__init__()
        self.ca_attention = ca_attention
        self.dim = dim
        self.ca_num_heads = ca_num_heads
        self.sa_num_heads = sa_num_heads
        self.act = nn.GELU()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.split_groups = dim // ca_num_heads
        if ca_attention == 1:
            self.v = nn.Linear(dim, dim, bias=qkv_bias)
            self.s = nn.Linear(dim, dim, bias=qkv_bias)
            for i in range(self.ca_num_heads):
                setattr(self, f"local_conv_{i+1}", nn.Conv2d(dim // ca_num_heads, dim // ca_num_heads, 3 + i * 2, 1, 1 + i, groups=dim // ca_num_heads))
            self.proj0 = nn.Conv2d(dim, dim * expand_ratio, 1, groups=self.split_groups)
            self.bn = nn.BatchNorm2d(dim * expand_ratio)
            self.proj1 = nn.Conv2d(dim * expand_ratio, dim, 1)
        else:
            self.scale = qk_scale or (dim // sa_num_heads) ** -0.5
            self.q = nn.Linear(dim, dim)
            self.kv = nn.Linear(dim, dim * 2)
            self.local_conv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        if self.ca_attention == 1:
            v = self.v(x)
            s = self.s(x).reshape(B, H, W, self.ca_num_heads, C // self.ca_num_heads).permute(3, 0, 4, 1, 2)
            for i in range(self.ca_num_heads):
                s_i = getattr(self, f"local_conv_{i+1}")(s[i]).reshape(B, self.split_groups, -1, H, W)
                s_out = s_i if i == 0 else torch.cat([s_out, s_i], 2)
            x = self.proj1(self.act(self.bn(self.proj0(s_out.reshape(B, C, H, W))))).reshape(B, C, N).permute(0, 2, 1) * v
        else:
            q = self.q(x).reshape(B, N, self.sa_num_heads, C // self.sa_num_heads).permute(0, 2, 1, 3)
            kv = self.kv(x).reshape(B, -1, 2, self.sa_num_heads, C // self.sa_num_heads).permute(2, 0, 3, 1, 4)
            attn = ((q @ kv[0].transpose(-2, -1)) * self.scale).softmax(-1)
            local = self.local_conv(kv[1].transpose(1, 2).reshape(B, N, C).transpose(1, 2).reshape(B, C, H, W)).reshape(B, C, N).transpose(1, 2)
            x = (attn @ kv[1]).transpose(1, 2).reshape(B, N, C) + local
        return self.proj_drop(self.proj(x))


class LegacyBlock(nn.Module):
    def __init__(self, dim, ca_num_heads, sa_num_heads, mlp_ratio=4.0, qkv_bias=False, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = LegacyAttention(dim, ca_num_heads, sa_num_heads, qkv_bias, None, attn_drop, drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x, H, W):
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        return x + self.drop_path(self.mlp(self.norm2(x), H, W))


class DDSABlock(nn.Module):
    def __init__(self, dim, sa_num_heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = DDSA_Attention(dim, sa_num_heads, drop, attn_drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x, H, W):
        attn_out = self.attn(self.norm1(x), H, W)
        x = x + self.drop_path(attn_out)
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        return x


# =========================================================
# 2. 骨干网络 DDS-Former
# =========================================================
class OverlapPatchEmbed(nn.Module):
    def __init__(self, patch_size=3, stride=2, in_chans=3, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, stride, patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        return self.norm(x.flatten(2).transpose(1, 2)), H, W


class Head(nn.Module):
    def __init__(self, head_conv, dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, dim, head_conv, 2, padding=3 if head_conv == 7 else 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(True),
            nn.Conv2d(dim, dim, 2, stride=2),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.conv(x)
        _, _, H, W = x.shape
        return self.norm(x.flatten(2).transpose(1, 2)), H, W


class SMT(nn.Module, PyTorchModelHubMixin):
    def __init__(self, num_classes=5, embed_dims=[64, 128, 256, 512], depths=[2, 2, 8, 1], sa_num_heads=[-1, -1, 8, 16], mlp_ratios=[4, 4, 4, 2], **kwargs):
        super().__init__()
        dpr = [x.item() for x in torch.linspace(0, 0.1, sum(depths))]
        self.patch_embed1 = Head(3, embed_dims[0])
        self.block1 = nn.ModuleList([LegacyBlock(embed_dims[0], 4, sa_num_heads[0], mlp_ratios[0], drop_path=dpr[i]) for i in range(depths[0])])
        self.norm1 = nn.LayerNorm(embed_dims[0])
        self.patch_embed2 = OverlapPatchEmbed(3, 2, embed_dims[0], embed_dims[1])
        self.block2 = nn.ModuleList([LegacyBlock(embed_dims[1], 4, sa_num_heads[1], mlp_ratios[1], drop_path=dpr[depths[0] + i]) for i in range(depths[1])])
        self.norm2 = nn.LayerNorm(embed_dims[1])
        self.patch_embed3 = OverlapPatchEmbed(3, 2, embed_dims[1], embed_dims[2])
        self.block3 = nn.ModuleList([DDSABlock(embed_dims[2], sa_num_heads[2], mlp_ratios[2], drop_path=dpr[sum(depths[:2]) + i]) for i in range(depths[2])])
        self.norm3 = nn.LayerNorm(embed_dims[2])
        self.patch_embed4 = OverlapPatchEmbed(3, 2, embed_dims[2], embed_dims[3])
        self.block4 = nn.ModuleList([DDSABlock(embed_dims[3], sa_num_heads[3], mlp_ratios[3], drop_path=dpr[sum(depths[:3]) + i]) for i in range(depths[3])])
        self.norm4 = nn.LayerNorm(embed_dims[3])

    def freeze_patch_emb(self):
        for param in self.patch_embed1.parameters():
            param.requires_grad = False

    def forward(self, x):
        x, h1, w1 = self.patch_embed1(x)
        for blk in self.block1:
            x = blk(x, h1, w1)
        f1 = self.norm1(x).reshape(x.shape[0], h1, w1, -1).permute(0, 3, 1, 2).contiguous()

        x, h2, w2 = self.patch_embed2(f1)
        for blk in self.block2:
            x = blk(x, h2, w2)
        f2 = self.norm2(x).reshape(x.shape[0], h2, w2, -1).permute(0, 3, 1, 2).contiguous()

        x, h3, w3 = self.patch_embed3(f2)
        for blk in self.block3:
            x = blk(x, h3, w3)
        f3 = self.norm3(x).reshape(x.shape[0], h3, w3, -1).permute(0, 3, 1, 2).contiguous()

        x, h4, w4 = self.patch_embed4(f3)
        for blk in self.block4:
            x = blk(x, h4, w4)
        f4 = self.norm4(x).reshape(x.shape[0], h4, w4, -1).permute(0, 3, 1, 2).contiguous()
        features = [f1, f2, f3, f4]
        return features


class FeatureFusionModule(nn.Module):
    def __init__(self, d=[64, 128, 256, 512]):
        super().__init__()

        # ------------------------------------------------------------
        # High-level branch:
        # f3 + f2 -> upsample to f1 resolution
        # output: fh, channel = d[1], resolution = f1
        # ------------------------------------------------------------
        self.h_up3 = UpConv(d[3], d[2])   # f3 -> f2 resolution
        self.h_refine = nn.Sequential(
            nn.Conv2d(d[2] * 2, d[2], 3, 1, 1),
            nn.BatchNorm2d(d[2]),
            nn.GELU()
        )

        self.h_up2 = UpConv(d[2], d[1])   # f2 -> f1 resolution
        self.h_out = nn.Sequential(
            nn.Conv2d(d[1], d[1], 3, 1, 1),
            nn.BatchNorm2d(d[1]),
            nn.GELU()
        )

        # ------------------------------------------------------------
        # Low-level branch:
        # f2 + f1 + f0
        # output: fl, channel = d[0], resolution = f0
        # ------------------------------------------------------------
        self.l_up2 = UpConv(d[2], d[1])   # f2 -> f1 resolution
        self.l_refine = nn.Sequential(
            nn.Conv2d(d[1] * 2, d[1], 3, 1, 1),
            nn.BatchNorm2d(d[1]),
            nn.GELU()
        )

        self.l_up1 = UpConv(d[1], d[0])   # f1 -> f0 resolution
        self.l_out = nn.Sequential(
            nn.Conv2d(d[0] * 2, d[0], 3, 1, 1),
            nn.BatchNorm2d(d[0]),
            nn.GELU()
        )

    def forward(self, f):
        f0, f1, f2, f3 = f[0], f[1], f[2], f[3]

        # High-level semantic feature: only f3 and f2 are used.
        h = self.h_up3(f3)
        h = self.h_refine(torch.cat([f2, h], dim=1))
        fh = self.h_out(self.h_up2(h))

        # Low-level detail feature: only f2, f1 and f0 are used.
        l = self.l_up2(f2)
        l = self.l_refine(torch.cat([f1, l], dim=1))
        fl = self.l_out(torch.cat([f0, self.l_up1(l)], dim=1))

        return fh, fl


class PGSFormer(nn.Module, PyTorchModelHubMixin):
    def __init__(self, num_classes=5, drop_path_rate=0.1, pretrained_backbone=None, max_epoch=50):
        super().__init__()
        self.encoder = SMT(num_classes=num_classes)
        self.neck = FeatureFusionModule()
        self.decoder = PrototypeGuidedUncertaintyDecoder(num_classes=num_classes)
        self.prle_reliability = ConstrainedPRLEReliability(num_signals=6)

    def forward(self, x, point_mask=None):
        sz = x.shape[-2:]
        fms = self.encoder(x)
        fh, fl = self.neck(fms)
        logits = self.decoder(fh, fl, sz)
        return {'logits': logits}
