import torch, torch.nn as nn
import torch.nn.functional as F

BLOCK, N_LAYER, N_HEAD, N_EMBD, VOCAB = 256, 8, 8, 512, 8192

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        xf = x.float(); xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight

def rope_tables(hd, T):
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
    f = torch.outer(torch.arange(T).float(), inv); return f.cos(), f.sin()

def apply_rope(x, cos, sin):
    T = x.size(2); cos = cos[:T][None, None].to(x.dtype); sin = sin[:T][None, None].to(x.dtype)
    x1, x2 = x[..., : x.size(-1) // 2], x[..., x.size(-1) // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD, bias=False)
        self.proj = nn.Linear(N_EMBD, N_EMBD, bias=False)
    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, N_HEAD, C // N_HEAD).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__(); h = int(8 / 3 * N_EMBD) // 64 * 64
        self.w1 = nn.Linear(N_EMBD, h, bias=False); self.w3 = nn.Linear(N_EMBD, h, bias=False)
        self.w2 = nn.Linear(h, N_EMBD, bias=False)
    def forward(self, x): return self.w2(F.silu(self.w1(x)) * self.w3(x))

class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.n1, self.n2 = RMSNorm(N_EMBD), RMSNorm(N_EMBD)
        self.attn, self.mlp = Attention(), SwiGLU()
    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin); return x + self.mlp(self.n2(x))

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, N_EMBD)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYER)])
        self.norm = RMSNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, VOCAB, bias=False); self.head.weight = self.tok.weight
        cos, sin = rope_tables(N_EMBD // N_HEAD, BLOCK)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
    def forward(self, idx):
        x = self.tok(idx)
        for b in self.blocks: x = b(x, self.cos, self.sin)
        return self.head(self.norm(x))