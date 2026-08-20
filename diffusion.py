import torch
import torch.nn as nn
import torch.nn.functional as F

import math

class GaussianDiffusion(nn.Module):
    def __init__(self, T=1000):
        super().__init__()
        
        s = 0.008
        t = torch.arange(0, T + 1)
        f = torch.cos(
            (((t / T) + s) / (1 + s)) * torch.pi / 2
        ) ** 2

        alpha_bar = f / f[0]
        betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
        betas = torch.clamp(betas, max=0.999)
        alphas = 1 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_ab", torch.sqrt(alpha_bar))
        self.register_buffer("sqrt_mab", torch.sqrt(1 - alpha_bar))

    def q_sample(self, x0, t, eps):
        a = self.sqrt_ab[t].view(-1, 1, 1, 1)
        b = self.sqrt_mab[t].view(-1, 1, 1, 1)
        return a * x0 + b * eps

class TimestepEmbedder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.SiLU(),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * 
                          torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None, :]          # [B, half]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)

class ConditionEmbedder(nn.Module):
    def __init__(self, dim, cond_dim=64):
        super().__init__()
        self.emb_b = nn.Embedding(12, cond_dim)
        self.emb_c = nn.Embedding(5, cond_dim)
        self.emb_p = nn.Embedding(3, cond_dim)
        self.proj = nn.Linear(cond_dim, dim)
        self.null_embed = nn.Parameter(torch.zeros(dim))

    def forward(self, breed, color, pattern, use_null=False):
        if use_null:
            return self.null_embed.expand(breed.shape[0], -1)
        c = self.emb_b(breed) + self.emb_c(color) + self.emb_p(pattern)
        return self.proj(c)

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, groups=32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)

    def forward(self, x, emb):
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        h = self.act(self.norm2(h))
        scale, shift = self.emb_proj(emb).chunk(2, dim=-1)
        scale = scale[:, :, None, None]
        shift = shift[:, :, None, None]
        h = h * (1 + scale) + shift
        h = self.conv2(h)
        return h + self.skip(x)

class AttentionBlock(nn.Module):
    def __init__(self, channels, groups=32):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)

        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)

        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(B, C, H * W).permute(0, 2, 1)
        k = k.view(B, C, H * W).permute(0, 2, 1)
        v = v.view(B, C, H * W).permute(0, 2, 1)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)

        out = out.permute(0, 2, 1).view(B, C, H, W)
        out = self.proj(out)

        return x + out                

class UNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=64, ch_mults=(1, 2, 4, 8),
                 attn_res=(2,3), emb_dim=256):
        super().__init__()

        self.time_embed = TimestepEmbedder(emb_dim)
        self.cond_embed = ConditionEmbedder(emb_dim)

        self.input_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        channels = [base_ch]

        for i, mult in enumerate(ch_mults):
            out_ch = base_ch * mult
            in_ch = channels[-1]

            blocks = []
            for _ in range(2):
                blocks.append(ResBlock(in_ch, out_ch, emb_dim))
                in_ch = out_ch
                if i in attn_res:
                    blocks.append(AttentionBlock(out_ch))
                channels.append(out_ch)

            self.down_blocks.append(nn.ModuleList(blocks))

            if i < len(ch_mults) - 1:
                self.down_samples.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))

        mid_ch = channels[-1]
        self.mid_block1 = ResBlock(mid_ch, mid_ch, emb_dim)
        self.mid_attn = AttentionBlock(mid_ch)
        self.mid_block2 = ResBlock(mid_ch, mid_ch, emb_dim)

        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        prev_ch = mid_ch

        for i in reversed(range(len(ch_mults))):
            mult = ch_mults[i]
            out_ch = base_ch * mult
            skip_ch = out_ch
            
            in_ch = prev_ch + skip_ch

            blocks = []
            for j in range(3):
                blocks.append(ResBlock(in_ch, out_ch, emb_dim))
                in_ch = out_ch
                if i in attn_res:
                    blocks.append(AttentionBlock(out_ch))

            self.up_blocks.append(nn.ModuleList(blocks))
            
            if i > 0:
                self.up_samples.append(nn.Upsample(scale_factor=2, mode="nearest"))
            
            prev_ch = out_ch

        self.out_norm = nn.GroupNorm(32, base_ch)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(base_ch, 3, 3, padding=1)

    def forward(self, x, t, breed, color, pattern, use_null=False):
        t_emb = self.time_embed(t)
        c_emb = self.cond_embed(breed, color, pattern, use_null)
        emb = t_emb + c_emb

        h = self.input_conv(x)
        skips = []

        for i, blocks in enumerate(self.down_blocks):
            for block in blocks:
                if isinstance(block, ResBlock):
                    h = block(h, emb)
                else:
                    h = block(h)
            
            skips.append(h)  # Seviye sonunda sadece 1 skip ekle
            
            if i < len(self.down_samples):
                h = self.down_samples[i](h)

        h = self.mid_block1(h, emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, emb)

        for i in range(len(self.up_blocks)):
            if i < len(self.up_samples):
                h = self.up_samples[i](h)

            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)

            blocks = self.up_blocks[i]
            for block in blocks:
                if isinstance(block, ResBlock):
                    h = block(h, emb)
                else:
                    h = block(h)

        h = self.out_norm(h)
        h = self.out_act(h)
        h = self.out_conv(h)

        return h

class DDIMSampler:
    def __init__(self, model, diffusion):
        self.model = model
        self.diff = diffusion
        self.T = diffusion.alpha_bar.shape[0]

    @torch.no_grad()
    def sample(self, shape, breed, color, pattern, 
               ddim_steps=50, eta=0.0, guidance_scale=3.0):
        device = next(self.model.parameters()).device
        B, C, H, W = shape
        
        x = torch.randn(shape, device=device)
        
        step_ratio = self.T // ddim_steps
        timesteps = (torch.arange(0, ddim_steps) * step_ratio).round().flip(0).long()
        
        t_emb_cond = self.model.time_embed(torch.zeros(B, dtype=torch.long, device=device))
        c_emb_cond = self.model.cond_embed(breed, color, pattern, use_null=False)
        
        c_emb_uncond = self.model.cond_embed(breed, color, pattern, use_null=True)
        
        for i, t in enumerate(timesteps):
            t_batch = t.expand(B).to(device)
            
            t_emb = self.model.time_embed(t_batch)
            
            emb_cond = t_emb + c_emb_cond
            emb_uncond = t_emb + c_emb_uncond

            eps_cond = self.model(x, t_batch, breed, color, pattern, use_null=False)
            eps_uncond = self.model(x, t_batch, breed, color, pattern, use_null=True)
            
            eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            
            at = self.diff.alpha_bar[t]
            at_prev = self.diff.alpha_bar[timesteps[i + 1]] if i < len(timesteps) - 1 else torch.tensor(1.0, device=device)
            
            x0_pred = (x - torch.sqrt(1 - at) * eps) / torch.sqrt(at)
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)  # Stabilite için
            
            x = torch.sqrt(at_prev) * x0_pred + torch.sqrt(1 - at_prev) * eps
            
            yield x, x0_pred
