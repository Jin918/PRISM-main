"""Compact reference model; not the original checkpoint-compatible network."""
import torch
from torch import nn
import torch.nn.functional as F


class APLBottleneck(nn.Module):
    """Archived APL operation: soft assignment and weighted pooling."""
    def __init__(self, dim, K=4, tau=0.1):
        super().__init__()
        self.K, self.tau = K, tau
        self.prototypes = nn.Parameter(torch.randn(K, dim) * 0.02)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        logits = torch.einsum('bnd,kd->bnk', self.q(x), self.k(self.prototypes)) / self.tau
        assign = F.softmax(logits, dim=-1)
        proto = torch.einsum('bnk,bnd->bkd', assign, x)
        return proto / (assign.sum(dim=1).unsqueeze(-1) + 1e-6), assign


class PRISMReference(nn.Module):
    """Illustrative encoders and fusion around the documented APL operation."""
    def __init__(self, n_wsi=500, wsi_dim=384, n_pathways=236, gene_dim=6292,
                 n_proto=4, tau=0.1, hidden=256, wsi_depth=2, gene_depth=1,
                 dropout=0.3, heads=4):
        super().__init__()
        self.wsi_shape = (n_wsi, wsi_dim)
        self.gene_shape = (n_pathways, gene_dim)
        self.wsi_pos = nn.Parameter(torch.zeros(1, n_wsi, wsi_dim))
        self.apl = APLBottleneck(wsi_dim, n_proto, tau)
        self.proto_pos = nn.Parameter(torch.zeros(1, n_proto, wsi_dim))
        self.gene_pos = nn.Parameter(torch.zeros(1, n_pathways, hidden))
        self.wsi_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            wsi_dim, heads, 2*wsi_dim, dropout, batch_first=True), wsi_depth)
        self.wsi_projection = nn.Linear(wsi_dim, hidden)
        self.gene_projection = nn.Linear(gene_dim, hidden)
        self.gene_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            hidden, heads, 2*hidden, dropout, batch_first=True), gene_depth)
        self.risk_head = nn.Sequential(nn.LayerNorm(2*hidden), nn.Linear(2*hidden, 1))

    def forward(self, wsi, pathways):
        if tuple(wsi.shape[1:]) != self.wsi_shape or tuple(pathways.shape[1:]) != self.gene_shape:
            raise ValueError('Inputs must match the configured WSI and pathway shapes.')
        if wsi.shape[0] != pathways.shape[0]:
            raise ValueError('Patient batches must be aligned.')
        proto, assign = self.apl(wsi + self.wsi_pos)
        morph = self.wsi_projection(self.wsi_encoder(proto + self.proto_pos))
        gene = self.gene_encoder(self.gene_projection(pathways) + self.gene_pos)
        # Illustrative cosine alignment; each pathway distributes weight over K prototypes.
        similarity = torch.einsum('bpd,bkd->bpk', F.normalize(gene, dim=-1),
                                  F.normalize(morph, dim=-1))
        alignment = (similarity / 0.1).softmax(dim=-1)
        context = alignment @ morph
        fused = torch.cat((gene.mean(dim=1), context.mean(dim=1)), dim=-1)
        return {'risk': self.risk_head(fused).squeeze(-1), 'assignment': assign,
                'alignment': alignment, 'morph': morph, 'gene': gene}
