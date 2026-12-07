"""
Models for the B1 supplementary experiments. Every model maps
storage_hist (B, N, T_in) -> quantiles (B, N, H, 3) ordered [q05, q50, q95].

PAPNVar with default flags is *exactly* the released PAPN (same parameter names,
so the paper's checkpoint papn_trained.pt loads into it). The flags switch off one
design element at a time for the ablation study.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_Q = 3
Z_90 = 1.645


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def _finish(q50, sigma):
    q = torch.stack([q50 - Z_90 * sigma, q50, q50 + Z_90 * sigma], dim=-1)
    q = torch.clamp(q, 0.0, 1.0)
    return torch.sort(q, dim=-1)[0]


# ----------------------------------------------------------------------------
# PAPN and its ablations
# ----------------------------------------------------------------------------
class ResidualEncoder(nn.Module):
    def __init__(self, T_in=60, hidden=64, n_layers=4, kernel=3, dropout=0.1):
        super().__init__()
        layers = []
        for i in range(n_layers):
            dil = 2 ** i
            layers += [nn.Conv1d(1 if i == 0 else hidden, hidden, kernel,
                                 padding=(kernel - 1) * dil, dilation=dil),
                       nn.GELU(), nn.Dropout(dropout)]
        self.tcn = nn.Sequential(*layers)
        self.T_in = T_in

    def forward(self, x):                       # x (BN, T_in, 1)
        h = self.tcn(x.transpose(1, 2))[:, :, :self.T_in]
        return h[:, :, -1]


class PAPNVar(nn.Module):
    """
    anchor    : True  -> q50 = last observation + residual          (PAPN)
                False -> q50 = sigmoid(head(features)), no anchor    (ablation)
    bound     : 'tanh' -> residual = tanh(.) * r0 * sqrt(h/H)       (PAPN)
                'none' -> residual = head(.) (unbounded)            (ablation)
    zero_init : True  -> last residual layer initialised to 0 (starts as persistence)
    sigma     : 'learned' -> input-dependent sigma_h                 (PAPN)
                'fixed'   -> one learnable sigma per horizon, same for every input
    """

    def __init__(self, T_in=60, H=30, hidden=64, n_layers=4, max_residual=0.6,
                 dropout=0.1, anchor=True, bound='tanh', zero_init=True, sigma='learned',
                 season=False, clim_table=None, encoder='tcn'):
        super().__init__()
        self.T_in, self.H = T_in, H
        self.anchor, self.bound, self.sigma_mode = anchor, bound, sigma
        self.season = season
        self.use_clim = clim_table is not None
        self.needs_calendar = season or self.use_clim
        head_in = hidden + (2 if season else 0)
        self.encoder_kind = encoder
        if encoder == 'tcn':
            self.encoder = ResidualEncoder(T_in, hidden, n_layers, dropout=dropout)
        else:   # ablation: one linear layer on the raw window instead of the TCN
            self.encoder = nn.Sequential(nn.Linear(T_in, hidden), nn.GELU())
        self.residual_head = nn.Sequential(nn.Linear(head_in, hidden), nn.GELU(),
                                           nn.Dropout(dropout), nn.Linear(hidden, H))
        if sigma == 'learned':
            self.uncertainty_head = nn.Sequential(nn.Linear(head_in, hidden), nn.GELU(),
                                                  nn.Dropout(dropout),
                                                  nn.Linear(hidden, 2 * H if self.use_clim else H))
        elif self.use_clim:   # ablation: widths = climatology widths x one learned factor per horizon
            self.u_fixed = nn.Parameter(torch.zeros(2 * H))
        else:
            self.sigma_raw = nn.Parameter(torch.full((H,), -2.0))
        scale = torch.sqrt(torch.arange(1, H + 1).float() / H)
        self.register_buffer('max_res_per_h', scale * max_residual)
        self.register_buffer('horizon_prior', scale.clone())
        if self.use_clim:
            # (12, H, 3) empirical q05/q50/q95 of the h-day change, per origin month (training years)
            self.register_buffer('clim', torch.as_tensor(clim_table, dtype=torch.float32))
            if zero_init and sigma == 'learned':
                nn.init.zeros_(self.uncertainty_head[-1].weight)
                nn.init.zeros_(self.uncertainty_head[-1].bias)
        if zero_init and anchor:
            nn.init.zeros_(self.residual_head[-1].weight)
            nn.init.zeros_(self.residual_head[-1].bias)

    def forward(self, storage_hist, month=None, doy=None):
        B, N, T = storage_hist.shape
        x = storage_hist.reshape(B * N, T, 1)
        feat = self.encoder(x) if self.encoder_kind == 'tcn' else self.encoder(x[..., 0])
        if self.season:
            ang = 2 * math.pi * doy.float() / 365.25                    # (B,)
            cal = torch.stack([torch.sin(ang), torch.cos(ang)], -1)     # (B, 2)
            cal = cal[:, None, :].expand(B, N, 2).reshape(B * N, 2)
            feat = torch.cat([feat, cal], dim=-1)
        raw = self.residual_head(feat)
        if self.use_clim:
            # climatology-anchored: starts exactly at seasonal dressed persistence
            last = storage_hist[:, :, -1].reshape(B * N, 1)
            mi = (month.long() - 1)[:, None].expand(B, N).reshape(B * N)
            C = self.clim[mi]                                           # (BN, H, 3)
            res = torch.tanh(raw) * self.max_res_per_h.unsqueeze(0) if self.bound == 'tanh' else raw
            q50 = last + C[..., 1] + res
            u_raw = self.uncertainty_head(feat) if self.sigma_mode == 'learned' else \
                self.u_fixed.unsqueeze(0).expand(B * N, -1)
            u = torch.clamp(u_raw, -3.0, 3.0)
            s_lo, s_hi = torch.exp(u[:, :self.H]), torch.exp(u[:, self.H:])
            lo = q50 - (C[..., 1] - C[..., 0]).clamp(min=1e-3) * s_lo
            hi = q50 + (C[..., 2] - C[..., 1]).clamp(min=1e-3) * s_hi
            q = torch.sort(torch.clamp(torch.stack([lo, q50, hi], -1), 0.0, 1.0), dim=-1)[0]
            return q.view(B, N, self.H, N_Q)
        if self.anchor:
            last = storage_hist[:, :, -1].reshape(B * N, 1)
            if self.bound == 'tanh':
                delta = torch.tanh(raw) * self.max_res_per_h.unsqueeze(0)
            else:
                delta = raw
            q50 = last + delta
        else:
            q50 = torch.sigmoid(raw)
        if self.sigma_mode == 'learned':
            sig = F.softplus(self.uncertainty_head(feat)) * self.horizon_prior.unsqueeze(0) + 1e-4
        else:
            sig = (F.softplus(self.sigma_raw) + 1e-4).unsqueeze(0).expand(B * N, -1)
        return _finish(q50, sig).view(B, N, self.H, N_Q)


class AnchoredLinear(nn.Module):
    """Persistence anchor + bounded *linear* residual on the 60-day window.
    Asks: is the nonlinear TCN needed at all, or does the anchor do the work?"""

    def __init__(self, T_in=60, H=30, max_residual=1.0):
        super().__init__()
        self.H = H
        self.res = nn.Linear(T_in, H)
        self.sig = nn.Linear(T_in, H)
        nn.init.zeros_(self.res.weight); nn.init.zeros_(self.res.bias)
        scale = torch.sqrt(torch.arange(1, H + 1).float() / H)
        self.register_buffer('max_res_per_h', scale * max_residual)
        self.register_buffer('horizon_prior', scale.clone())

    def forward(self, storage_hist):
        B, N, T = storage_hist.shape
        x = storage_hist.reshape(B * N, T)
        last = x[:, -1:]
        z = x - last                                  # window relative to the anchor
        q50 = last + torch.tanh(self.res(z)) * self.max_res_per_h.unsqueeze(0)
        sig = F.softplus(self.sig(z)) * self.horizon_prior.unsqueeze(0) + 1e-4
        return _finish(q50, sig).view(B, N, self.H, N_Q)


# ----------------------------------------------------------------------------
# deep baselines (storage-only, same input as PAPN)
# ----------------------------------------------------------------------------
def _sincos(n, d):
    pe = torch.zeros(n, d)
    pos = torch.arange(n, dtype=torch.float).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2).float() * -(math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class _EncLayer(nn.Module):
    def __init__(self, d, heads, d_ff, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.n1(x)
        x = x + self.drop(self.attn(y, y, y, need_weights=False)[0])
        return x + self.drop(self.ff(self.n2(x)))


class QTransformer(nn.Module):
    """Patch-based quantile Transformer (single backbone of the ProbHydro model)."""

    def __init__(self, T_in=60, H=30, patch=7, d_model=64, heads=4, layers=3, d_ff=128, dropout=0.1):
        super().__init__()
        self.H, self.patch = H, patch
        self.np_ = (T_in - patch) // patch + 1
        self.embed = nn.Linear(patch, d_model)
        self.register_buffer('pos', _sincos(self.np_, d_model).unsqueeze(0))
        self.layers = nn.ModuleList([_EncLayer(d_model, heads, d_ff, dropout) for _ in range(layers)])
        self.trunk = nn.Sequential(nn.Flatten(1), nn.Dropout(dropout),
                                   nn.Linear(self.np_ * d_model, d_ff), nn.GELU(), nn.Dropout(dropout))
        self.heads = nn.ModuleList([nn.Linear(d_ff, H) for _ in range(N_Q)])

    def forward(self, storage_hist):
        B, N, T = storage_hist.shape
        x = storage_hist.reshape(B * N, T)
        p = x.unfold(1, self.patch, self.patch)[:, :self.np_]      # (BN, np, patch)
        h = self.embed(p) + self.pos
        for lyr in self.layers:
            h = lyr(h)
        t = self.trunk(h)
        q = torch.sigmoid(torch.stack([hd(t) for hd in self.heads], dim=-1))
        return torch.sort(q, dim=-1)[0].view(B, N, self.H, N_Q)


class TFTLite(nn.Module):
    """Simplified Temporal Fusion Transformer: gated input, LSTM, self-attention, quantile head."""

    def __init__(self, T_in=60, H=30, d=64, heads=4, dropout=0.1):
        super().__init__()
        self.H = H
        self.inp = nn.Linear(1, d)
        self.glu = nn.Linear(d, 2 * d)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.grn = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.head = nn.Linear(d, H * N_Q)

    def forward(self, storage_hist):
        B, N, T = storage_hist.shape
        x = self.inp(storage_hist.reshape(B * N, T, 1))
        x = F.glu(self.glu(x), dim=-1)
        h, _ = self.lstm(x)
        a = self.attn(h, h, h, need_weights=False)[0]
        h = self.norm1(h + a)[:, -1]
        h = self.norm2(h + self.grn(h))
        q = torch.sigmoid(self.head(h).view(B * N, self.H, N_Q))
        return torch.sort(q, dim=-1)[0].view(B, N, self.H, N_Q)


class DeepARDirect(nn.Module):
    """DeepAR-style LSTM with a Gaussian output for every horizon (direct, not sampled).
    hidden=64, layers=2 gives 54,332 parameters, the DeepAR size reported in the paper."""
    gaussian = True

    def __init__(self, T_in=60, H=30, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.H = H
        self.lstm = nn.LSTM(1, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 2 * H)

    def dist(self, storage_hist):
        B, N, T = storage_hist.shape
        h, _ = self.lstm(storage_hist.reshape(B * N, T, 1))
        o = self.head(h[:, -1])
        mu = torch.sigmoid(o[:, :self.H])
        sig = F.softplus(o[:, self.H:]) + 1e-4
        return mu, sig

    def forward(self, storage_hist):
        B, N, _ = storage_hist.shape
        mu, sig = self.dist(storage_hist)
        return _finish(mu, sig).view(B, N, self.H, N_Q)


# ----------------------------------------------------------------------------
# size matching
# ----------------------------------------------------------------------------
def _closest(build, grid, target):
    best = None
    for cfg in grid:
        m = build(cfg)
        k = n_params(m)
        if best is None or abs(k - target) < abs(best[1] - target):
            best = (cfg, k)
    return best


def size_config(family, target, T_in=60, H=30):
    """Return (kwargs, n_params) of the configuration whose size is closest to target."""
    if family == 'qt':
        # keep the full model's shape (1 encoder layer, d_ff = 2 * d_model); scale width only
        grid = [dict(d_model=d, heads=4, layers=1, d_ff=2 * d) for d in range(16, 129, 4)]
        return _closest(lambda c: QTransformer(T_in, H, **c), grid, target)
    if family == 'tft':
        grid = [dict(d=d, heads=4) for d in range(16, 129, 4)]
        return _closest(lambda c: TFTLite(T_in, H, **c), grid, target)
    if family == 'deepar':
        # keep two LSTM layers as in the full model; scale width only
        grid = [dict(hidden=h, layers=2) for h in range(16, 129, 1)]
        return _closest(lambda c: DeepARDirect(T_in, H, **c), grid, target)
    raise ValueError(family)


# parameter counts reported in Table 2 of the submitted manuscript
PAPER_SIZES = {'qt': 110234, 'tft': 81114, 'deepar': 54332}


def build_model(name, T_in=60, H=30, **kw):
    """name examples: papn | papn_season | papn_clim | papn_clim_{noseason,nobound,noinit,fixwidth,linear} | papn_noanchor | papn_nobound | papn_noinit | papn_fixsigma |
    anchored_linear | qt_full | qt_matched | tft_full | tft_matched | deepar_full | deepar_matched"""
    hidden = kw.get('hidden', 64)
    n_layers = kw.get('n_layers', 4)
    r0 = kw.get('max_residual', 1.0)
    base = dict(T_in=T_in, H=H, hidden=hidden, n_layers=n_layers, max_residual=r0)
    if name == 'papn':
        return PAPNVar(**base), {}
    if name == 'papn_noanchor':
        return PAPNVar(**base, anchor=False), {}
    if name == 'papn_nobound':
        return PAPNVar(**base, bound='none'), {}
    if name == 'papn_noinit':
        return PAPNVar(**base, zero_init=False), {}
    if name == 'papn_fixsigma':
        return PAPNVar(**base, sigma='fixed'), {}
    if name == 'papn_season':
        return PAPNVar(**base, season=True), {}
    if name.startswith('papn_clim'):
        if kw.get('clim_table') is None:
            raise ValueError('papn_clim needs clim_table (built from the training years)')
        v = dict(season=True, clim_table=kw['clim_table'])
        abl = name[len('papn_clim'):].lstrip('_')
        if abl == 'noseason':
            v['season'] = False             # calendar features removed from the network
        elif abl == 'nobound':
            v['bound'] = 'none'             # unbounded residual
        elif abl == 'noinit':
            v['zero_init'] = False          # random init: does not start at dressed persistence
        elif abl == 'fixwidth':
            v['sigma'] = 'fixed'            # interval widths not input-dependent
        elif abl == 'linear':
            v['encoder'] = 'linear'         # TCN replaced by one linear layer
        elif abl:
            raise ValueError(f'unknown papn_clim variant: {name}')
        return PAPNVar(**base, **v), {}
    if name == 'anchored_linear':
        return AnchoredLinear(T_in, H, r0), {}
    fam, size = name.split('_')
    target = PAPER_SIZES[fam] if size == 'full' else n_params(PAPNVar(T_in=T_in, H=H))
    cfg, _ = size_config(fam, target, T_in, H)
    cls = {'qt': QTransformer, 'tft': TFTLite, 'deepar': DeepARDirect}[fam]
    return cls(T_in, H, **cfg), cfg
