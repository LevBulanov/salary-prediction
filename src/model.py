import torch
from torch import nn


def make_mlp(in_dim, dims, p, out_dim=None):
    layers, d = [], in_dim
    for h in dims:
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(p)]
        d = h
    if out_dim is not None:
        layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers), d


class SalaryNet(nn.Module):
    def __init__(
        self,
        text_in_dim,
        n_loc,
        n_com,
        loc_qdim,
        com_qdim,
        cat_emb=32,
        qwen_proj=32,
        num_dim=2,
        text_dims=(1024, 512, 256),
        head_dims=(256, 64),
        num_proj_dim=32,
        p_text=0.3,
        p_head=0.3,
        emb_drop=0.2,
        loc_drop=0.0,
    ):
        super().__init__()
        self.text_proj, text_out = make_mlp(text_in_dim, text_dims, p_text)

        self.num_proj = nn.Sequential(
            nn.Linear(num_dim, num_proj_dim), nn.LayerNorm(num_proj_dim), nn.GELU()
        )

        self.loc_emb = nn.Embedding(n_loc, cat_emb)
        self.com_emb = nn.Embedding(n_com, cat_emb)
        self.emb_drop = nn.Dropout(emb_drop)
        self.loc_drop = nn.Dropout(loc_drop)

        self.loc_qproj = nn.Sequential(nn.Linear(loc_qdim, qwen_proj), nn.GELU())
        self.com_qproj = nn.Sequential(nn.Linear(com_qdim, qwen_proj), nn.GELU())

        fused = text_out + num_proj_dim + (cat_emb + qwen_proj) * 2
        self.head, _ = make_mlp(fused, head_dims, p_head, out_dim=1)

    def forward(self, X):
        text, loc_l, com_l, loc_q, com_q, nums = X
        t = self.text_proj(text)
        location = torch.cat(
            [self.loc_drop(self.loc_emb(loc_l)), self.loc_qproj(loc_q)], 1
        )
        c = torch.cat([self.emb_drop(self.com_emb(com_l)), self.com_qproj(com_q)], 1)
        n = self.num_proj(nums)
        return self.head(torch.cat([t, location, c, n], 1)).squeeze(1)


def build_dims_from_params(p):
    """Восстанавливает text_dims / head_dims из словаря параметров Optuna."""
    text_depth, head_depth = p["text_depth"], p["head_depth"]
    text_w0, head_w0, hidden = p["text_w0"], p["head_w0"], p["hidden"]

    if text_depth > 1:
        text_dims = tuple(
            round(text_w0 * (hidden / text_w0) ** (i / (text_depth - 1)))
            for i in range(text_depth)
        )
    else:
        text_dims = (hidden,)

    head_dims = tuple(max(32, head_w0 // (2**i)) for i in range(head_depth))
    return text_dims, head_dims
