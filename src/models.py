import torch
from torch import nn
from .generate_data import VOCAB_SIZE, MAX_LENGTH

class TemporalTransformer(nn.Module):
    def __init__(self, hidden_dim=64, layers=2, heads=4, dropout=.1, use_time=True):
        super().__init__()
        self.use_time = use_time
        self.event = nn.Embedding(VOCAB_SIZE, hidden_dim, padding_idx=0)
        self.position = nn.Embedding(MAX_LENGTH, hidden_dim)
        # Identical parameter count for ablation; order-only receives zero time vectors.
        self.time_projection = nn.Sequential(nn.Linear(2, hidden_dim),nn.GELU(),nn.Linear(hidden_dim,hidden_dim))
        layer = nn.TransformerEncoderLayer(hidden_dim, heads, hidden_dim*2, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim,hidden_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,1))
    def forward(self, codes, times):
        mask = codes.eq(0)
        x = self.event(codes) + self.position(torch.arange(codes.shape[1],device=codes.device))[None]
        x = x + self.time_projection(times if self.use_time else torch.zeros_like(times))
        x = self.encoder(self.norm(x),src_key_padding_mask=mask)
        x = x.masked_fill(mask.unsqueeze(-1),0).sum(1)/(~mask).sum(1,keepdim=True).clamp_min(1)
        return self.head(x).squeeze(-1)

def build_model(cfg, use_time):
    return TemporalTransformer(**{k:cfg[k] for k in ('hidden_dim','layers','heads','dropout')},use_time=use_time)
