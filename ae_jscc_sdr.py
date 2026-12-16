#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ae_jscc_sdr.py -- Channel-aware AE-JSCC for low-cost SDR links (reproducible simulation).

Implements exactly the system model of the manuscript
"Channel-Aware AE-JSCC ... (IEEE Access draft)", Sections III-V:

  encoder : Conv3x3/s2 -> PReLU -> FiLM -> Conv3x3/s2 -> PReLU -> FiLM -> Conv3x3/s1 -> power norm
  channel : y_i = h * exp(j 2 pi (f_d/R_s + eps) i) * z_i + w_i,  w ~ CN(0, 1/SNR)
            h = 1 (AWGN) | CN(0,1) (Rayleigh) | Rician(K) with random LoS phase
            f_d = v f_c / c ; eps ~ U[-ppm*1e-6*f_c/R_s, +ppm*1e-6*f_c/R_s]
            optional Rapp PA before the channel
  receiver: z_hat = y / h_hat ,  h_hat = h + e ,  e ~ CN(0, 1/(N_p * SNR))  (LS estimate from N_p pilots)
  decoder : Conv3x3 -> PReLU -> FiLM -> ConvT/s2 -> PReLU -> FiLM -> ConvT/s2 -> sigmoid
  FiLM    : s = SNR_in_dB / 20 -> MLP(1 -> 32 -> 2F) -> (1 + gamma) * h + beta

Every number that goes into the paper is produced by `eval` and written to a CSV with one row per
test image; `report` builds every table and figure from those CSVs only.

Commands
  python ae_jscc_sdr.py smoke                                   # 1-2 min CPU check on synthetic data
  python ae_jscc_sdr.py train  --config configs/main.yaml --seed 0
  python ae_jscc_sdr.py eval   --config configs/main.yaml --seed 0
  python ae_jscc_sdr.py run    --config configs/main.yaml --seeds 0,1,2,3,4   # train + eval each seed
  python ae_jscc_sdr.py report --config configs/main.yaml               # tables + figures over seeds
  python ae_jscc_sdr.py report-cbr --configs configs/cbr_c4.yaml,configs/main.yaml,configs/cbr_c16.yaml

Output layout (all under runs/<experiment>/)
  seed<k>/config_resolved.yaml   resolved config + sha256, torch version, device
  seed<k>/train_log.csv          epoch, lr, train_mse, val_psnr, seconds
  seed<k>/model_best.pt          checkpoint with best validation PSNR
  seed<k>/eval_images.csv.gz     seed, scenario, snr_db, realization, image_idx, psnr_db, ssim
  seed<k>/eval_latent.json       per-SNR symbol magnitude and per-frame PAPR statistics
  seed<k>/latent_samples.npz     symbol samples for constellation plots
  seed<k>/papr_frames.npz        per-frame PAPR (dB) for CCDF plots
  seed<k>/summary.json           parameters, MACs, latency, best epoch
  report/                        tables (.csv, .tex) and figures (.pdf) built from the files above
"""
import argparse
import copy
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import random
import sys
import time

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')   # Apple-silicon: run ops MPS lacks on the CPU

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

C_LIGHT = 299_792_458.0

# ==========================================================================================
# 1. Configuration
# ==========================================================================================


def deep_update(base, new):
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path):
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if 'base' in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop('base'))
        cfg = deep_update(load_config(base_path), cfg)
    return cfg


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def run_dir(cfg, seed):
    d = os.path.join(cfg['output_root'], cfg['experiment'], f'seed{seed}')
    os.makedirs(d, exist_ok=True)
    return d


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if getattr(torch, 'mps', None) is not None and hasattr(torch.mps, 'manual_seed'):
        try:
            torch.mps.manual_seed(seed)
        except Exception:                                          # noqa: BLE001
            pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


_DEVICE_CACHE = {}


def _mps_works():
    """Run one small forward/backward of the complex channel layer on MPS; any failure -> False."""
    try:
        dev = torch.device('mps')
        gen = torch.Generator(device=dev).manual_seed(0)
        z = torch.randn(4, 8, 2, device=dev, requires_grad=True)
        zc = power_normalize(torch.complex(z[..., 0], z[..., 1]))
        f = lambda v: torch.full((4,), float(v), device=dev)
        zh, _ = channel(zc, f(10), torch.tensor([0, 1, 2, 2], device=dev), f(6), f(3), f(0.5),
                        dict(fc_hz=2.45e9, rs_hz=1e6, n_pilots=16), pa=dict(model='rapp', a_sat=1.2, p=2), gen=gen)
        (zh.real ** 2 + zh.imag ** 2).mean().backward()
        return bool(torch.isfinite(z.grad).all())
    except Exception as e:                                         # noqa: BLE001
        print(f'[device] MPS test failed ({type(e).__name__}: {str(e)[:120]}); using CPU')
        return False


def get_device(name):
    """auto: CUDA if present, else Apple MPS if it passes a self-test, else CPU."""
    if name in _DEVICE_CACHE:
        return _DEVICE_CACHE[name]
    if name == 'auto':
        if torch.cuda.is_available():
            dev = torch.device('cuda')
        elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available() and _mps_works():
            dev = torch.device('mps')
        else:
            dev = torch.device('cpu')
    elif name == 'mps':
        dev = torch.device('mps') if _mps_works() else torch.device('cpu')
    else:
        dev = torch.device(name)
    _DEVICE_CACHE[name] = dev
    return dev


# ==========================================================================================
# 2. Model
# ==========================================================================================


class FiLM(nn.Module):
    """SNR-conditioned feature-wise affine transform: (1 + gamma) * h + beta.

    The last layer is zero-initialised so that the network starts as an unconditioned model."""

    def __init__(self, n_feat, hidden=32, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.n_feat = n_feat
        if enabled:
            self.mlp = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2 * n_feat))
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)

    def forward(self, h, s):
        if not self.enabled:
            return h
        gb = self.mlp(s)                                          # (N, 2F)
        gamma, beta = gb[:, :self.n_feat], gb[:, self.n_feat:]
        return (1 + gamma)[:, :, None, None] * h + beta[:, :, None, None]


class Encoder(nn.Module):
    def __init__(self, c_out, film=True, film_hidden=32):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 3, stride=2, padding=1)
        self.a1 = nn.PReLU(32)
        self.f1 = FiLM(32, film_hidden, film)
        self.c2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.a2 = nn.PReLU(64)
        self.f2 = FiLM(64, film_hidden, film)
        self.c3 = nn.Conv2d(64, c_out, 3, stride=1, padding=1)

    def forward(self, x, s):
        h = self.f1(self.a1(self.c1(x)), s)
        h = self.f2(self.a2(self.c2(h)), s)
        return self.c3(h)                                          # (N, C_out, 8, 8) real


class Decoder(nn.Module):
    def __init__(self, c_out, film=True, film_hidden=32):
        super().__init__()
        self.c1 = nn.Conv2d(c_out, 64, 3, stride=1, padding=1)
        self.a1 = nn.PReLU(64)
        self.f1 = FiLM(64, film_hidden, film)
        self.t2 = nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1)
        self.a2 = nn.PReLU(32)
        self.f2 = FiLM(32, film_hidden, film)
        self.t3 = nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1)

    def forward(self, r, s):
        h = self.f1(self.a1(self.c1(r)), s)
        h = self.f2(self.a2(self.t2(h)), s)
        return torch.sigmoid(self.t3(h))


def to_complex(feat):
    """(N, C, H, W) real -> (N, k) complex: first C/2 maps are I, last C/2 are Q."""
    n, c, _, _ = feat.shape
    i, q = feat[:, :c // 2], feat[:, c // 2:]
    return torch.complex(i.reshape(n, -1), q.reshape(n, -1))


def to_real(z, c, hw):
    n = z.shape[0]
    return torch.cat([z.real.reshape(n, c // 2, hw, hw), z.imag.reshape(n, c // 2, hw, hw)], dim=1)


def power_normalize(z):
    p = (z.real ** 2 + z.imag ** 2).mean(dim=1, keepdim=True)
    return z / torch.sqrt(p + 1e-12)


def rapp_pa(z, a_sat, p):
    amp = torch.abs(z)
    g = 1.0 / (1.0 + (amp / a_sat) ** (2 * p)) ** (1.0 / (2 * p))
    return z * g


def papr_db(z):
    pw = z.real ** 2 + z.imag ** 2
    return 10 * torch.log10(pw.max(dim=1).values / pw.mean(dim=1).clamp_min(1e-12))


# ==========================================================================================
# 3. Channel layer (differentiable w.r.t. the transmitted symbols)
# ==========================================================================================

CHANNEL_IDS = {'awgn': 0, 'rayleigh': 1, 'rician': 2}


def _crandn(shape, device, gen=None):
    re = torch.randn(shape, device=device, generator=gen)
    im = torch.randn(shape, device=device, generator=gen)
    return torch.complex(re, im) / math.sqrt(2.0)


def _rand(shape, device, gen=None):
    return torch.rand(shape, device=device, generator=gen)


def channel(z, snr_db, ch_id, k_db, v_mps, cfo_ppm, phy, pa=None, gen=None):
    """z: (N, k) complex unit-power symbols. Per-sample tensors: snr_db, ch_id, k_db, v_mps, cfo_ppm (N,).

    Returns (z_hat, info) where z_hat is the equalised symbol vector seen by the decoder."""
    n, k = z.shape
    dev = z.device
    if pa is not None and pa.get('model', 'none') == 'rapp':
        z = rapp_pa(z, pa['a_sat'], pa['p'])

    # flat-fading coefficient, constant over the frame
    h_ray = _crandn((n,), dev, gen)
    kk = 10 ** (k_db / 10)
    theta = 2 * math.pi * _rand((n,), dev, gen)
    h_ric = torch.sqrt(kk / (kk + 1)) * torch.exp(1j * theta) + torch.sqrt(1 / (kk + 1)) * _crandn((n,), dev, gen)
    h = torch.where(ch_id == 0, torch.ones_like(h_ray),
                    torch.where(ch_id == 1, h_ray, h_ric.to(h_ray.dtype)))

    # deterministic phase ramp from Doppler shift and residual CFO (per frame)
    fd = v_mps * phy['fc_hz'] / C_LIGHT
    eps_max = cfo_ppm * 1e-6 * phy['fc_hz'] / phy['rs_hz']
    eps = (2 * _rand((n,), dev, gen) - 1) * eps_max
    idx = torch.arange(k, device=dev, dtype=torch.float32)
    phase = 2 * math.pi * (fd / phy['rs_hz'] + eps)[:, None] * idx[None, :]
    ramp = torch.exp(1j * phase)

    noise_var = 10 ** (-snr_db / 10)                              # unit symbol power
    w = torch.sqrt(noise_var)[:, None] * _crandn((n, k), dev, gen)
    y = h[:, None] * ramp * z + w

    # pilot-based LS estimate, fixed over the frame
    n_p = phy['n_pilots']
    if n_p > 0:
        e = torch.sqrt(noise_var / n_p) * _crandn((n,), dev, gen)
        h_hat = h + e
    else:
        h_hat = h
    z_hat = y / h_hat[:, None]
    return z_hat, dict(h=h, h_hat=h_hat, eps=eps)


def sample_train_channel(n, cfg, dev):
    tr = cfg['train']
    snr = tr['snr_min_db'] + (tr['snr_max_db'] - tr['snr_min_db']) * torch.rand(n, device=dev)
    if tr.get('channel_draw', 'per_sample') == 'per_batch':
        pick = lambda choices: torch.full((n,), float(random.choice(choices)), device=dev)
    else:
        pick = lambda choices: torch.tensor(choices, device=dev, dtype=torch.float32)[
            torch.randint(len(choices), (n,), device=dev)]
    ch = pick([CHANNEL_IDS[c] for c in tr['channels']]).long()
    kdb = pick(tr['k_factors_db'])
    v = pick(tr['speeds_mps'])
    cfo = torch.full((n,), float(tr['cfo_ppm']), device=dev)
    return snr, ch, kdb, v, cfo


def scenario_tensors(sc, n, snr_db, dev):
    f = lambda v: torch.full((n,), float(v), device=dev)
    return f(snr_db), f(CHANNEL_IDS[sc['channel']]).long(), f(sc.get('k_db', 0.0)), f(sc.get('v_mps', 0.0)), \
        f(sc.get('cfo_ppm', 0.0))


class AEJSCC(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg['model']
        self.c_out = m['c_out']
        assert self.c_out % 2 == 0
        self.enc = Encoder(self.c_out, m['film'], m['film_hidden'])
        self.dec = Decoder(self.c_out, m['film'], m['film_hidden'])
        p = cfg['phy']                                             # YAML may read 2.45e9 as a string: coerce
        self.phy = dict(fc_hz=float(p['fc_hz']), rs_hz=float(p['rs_hz']), n_pilots=int(p['n_pilots']))

    @staticmethod
    def snr_feature(snr_db):
        return (snr_db / 20.0)[:, None]

    def encode(self, x, snr_in_db):
        z = to_complex(self.enc(x, self.snr_feature(snr_in_db)))
        return power_normalize(z)

    def forward(self, x, snr_db, ch, kdb, v, cfo, snr_in_db=None, pa=None, gen=None, return_z=False):
        snr_in = snr_db if snr_in_db is None else snr_in_db      # SNR value fed to FiLM at both ends
        z = self.encode(x, snr_in)
        z_hat, _ = channel(z, snr_db, ch, kdb, v, cfo, self.phy, pa=pa, gen=gen)
        x_hat = self.dec(to_real(z_hat, self.c_out, x.shape[-1] // 4), self.snr_feature(snr_in))
        return (x_hat, z) if return_z else x_hat


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(model, cfg, dev):
    """Multiply-accumulates of one encoder + decoder pass (Conv, ConvT, Linear, FiLM affine)."""
    macs = [0]

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            macs[0] += out.numel() // out.shape[0] * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.ConvTranspose2d):
            x = inp[0]
            macs[0] += x.numel() // x.shape[0] * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear):
            macs[0] += m.in_features * m.out_features
        elif isinstance(m, FiLM) and m.enabled:
            macs[0] += out.numel() // out.shape[0]

    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear, FiLM))]
    model.eval()
    with torch.no_grad():
        x = torch.rand(1, 3, 32, 32, device=dev)
        model(x, *scenario_tensors(dict(channel='awgn'), 1, 10.0, dev))
    for h in hs:
        h.remove()
    return macs[0]


# ==========================================================================================
# 4. Data
# ==========================================================================================


def _cifar(cfg, train):
    import torchvision
    import torchvision.transforms as T
    return torchvision.datasets.CIFAR10(root=cfg['data']['root'], train=train, download=True, transform=T.ToTensor())


def load_tensors(cfg, dev_cpu=torch.device('cpu')):
    """Returns (x_train, x_val, x_test) as float tensors in [0,1], shape (N,3,32,32).

    The train/val split uses its own fixed seed (data.split_seed), independent of the training seed,
    so every training seed sees the same validation images."""
    d = cfg['data']
    if d['name'] == 'synthetic':
        g = torch.Generator().manual_seed(d['split_seed'])
        smooth = lambda n: F.interpolate(torch.rand(n, 3, 8, 8, generator=g), size=32, mode='bilinear',
                                         align_corners=False)
        return smooth(d['synthetic_n_train']), smooth(d['synthetic_n_val']), smooth(d['synthetic_n_test'])
    tr, te = _cifar(cfg, True), _cifar(cfg, False)
    x_all = torch.from_numpy(tr.data).permute(0, 3, 1, 2).float() / 255.0
    x_test = torch.from_numpy(te.data).permute(0, 3, 1, 2).float() / 255.0
    if d.get('train_first_n'):                                   # draft-v1 recipe: first N images, no val split
        x_train = x_all[:d['train_first_n']]
        x_val = x_all[-d['n_val']:]
    else:
        perm = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(d['split_seed']))
        x_val, x_train = x_all[perm[:d['n_val']]], x_all[perm[d['n_val']:]]
    if d.get('test_first_n'):
        x_test = x_test[:d['test_first_n']]
    return x_train, x_val, x_test


# ==========================================================================================
# 5. Metrics
# ==========================================================================================


def psnr_per_image(x_hat, x):
    mse = ((x_hat - x) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


_SSIM_WIN = {}


def ssim_per_image(x_hat, x, win=11, sigma=1.5):
    """Gaussian-window SSIM (Wang et al. 2004), per image, channels averaged, data range 1."""
    key = (x.device, win)
    if key not in _SSIM_WIN:
        ax = torch.arange(win, dtype=torch.float32) - (win - 1) / 2
        g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
        g = (g / g.sum())
        _SSIM_WIN[key] = (g[:, None] * g[None, :]).expand(3, 1, win, win).contiguous().to(x.device)
    w = _SSIM_WIN[key]
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1, mu2 = F.conv2d(x_hat, w, groups=3), F.conv2d(x, w, groups=3)
    s11 = F.conv2d(x_hat * x_hat, w, groups=3) - mu1 ** 2
    s22 = F.conv2d(x * x, w, groups=3) - mu2 ** 2
    s12 = F.conv2d(x_hat * x, w, groups=3) - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return m.flatten(1).mean(1)


# ==========================================================================================
# 6. Legacy separation baseline of draft v1 (kept only to reproduce Table I of the draft)
# ==========================================================================================


def legacy_qam16_baseline(x, snr_db, sc, gen=None):
    """4x average-pool -> 2-bit uniform quantisation (384 bits) -> rate-1/2 repetition (768 bits)
    -> natural-mapped 16-QAM (192 symbols) -> single-tap fading with ideal CSI -> hard decision
    -> repetition decoded with an OR rule -> nearest-neighbour 4x upsampling.

    Assumptions not stated in the draft are marked ASSUMPTION; this baseline is NOT the one to publish."""
    n, dev = x.shape[0], x.device
    v = F.avg_pool2d(x, 4)                                        # (N,3,8,8) = 192 values
    q = torch.clamp(torch.floor(v * 4), 0, 3).long().flatten(1)   # 2 bits per value
    bits = torch.stack([(q >> 1) & 1, q & 1], dim=-1).flatten(1)  # (N,384) MSB first
    coded = bits.repeat_interleave(2, dim=1)                      # (N,768) repetition
    b4 = coded.view(n, -1, 4)                                     # (N,192,4)
    lv = torch.tensor([-3., -1., 1., 3.], device=dev) / math.sqrt(10)
    i_idx, q_idx = b4[..., 0] * 2 + b4[..., 1], b4[..., 2] * 2 + b4[..., 3]   # natural (non-Gray) mapping
    s = torch.complex(lv[i_idx], lv[q_idx])
    snr_t, ch, kdb, vv, _ = scenario_tensors(sc, n, snr_db, dev)
    no_cfo = torch.zeros(n, device=dev)
    phy = dict(fc_hz=2.45e9, rs_hz=1e6, n_pilots=0)               # ideal CSI, no CFO (as stated in the draft)
    s_hat, _ = channel(s, snr_t, ch, kdb, vv * 0, no_cfo, phy, gen=gen)
    di = torch.argmin((s_hat.real[..., None] - lv) ** 2, dim=-1)
    dq = torch.argmin((s_hat.imag[..., None] - lv) ** 2, dim=-1)
    rb = torch.stack([di >> 1, di & 1, dq >> 1, dq & 1], dim=-1).flatten(1)   # (N,768)
    rb = rb.view(n, -1, 2)
    dec = rb[..., 0] | rb[..., 1]                                 # OR rule, as described in the draft
    dec = dec.view(n, -1, 2)
    q_hat = dec[..., 0] * 2 + dec[..., 1]
    v_hat = ((q_hat.float() + 0.5) / 4).view(n, 3, 8, 8)
    return F.interpolate(v_hat, scale_factor=4, mode='nearest')   # ASSUMPTION: nearest upsampling


# ==========================================================================================
# 7. Training
# ==========================================================================================


@torch.no_grad()
def validate(model, x_val, cfg, dev):
    """Deterministic validation: fixed SNR grid, mixed training channels, fixed channel seed."""
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(cfg['eval']['channel_seed'] + 999)
    tr = cfg['train']
    scen = [dict(channel=c, k_db=kd, v_mps=0.0, cfo_ppm=tr['cfo_ppm'])
            for c in tr['channels'] for kd in (tr['k_factors_db'] if c == 'rician' else [0.0])]
    psnrs = []
    bs = cfg['eval']['batch_size']
    for sc in scen:
        for snr in cfg['eval']['snr_db']:
            for i in range(0, len(x_val), bs):
                x = x_val[i:i + bs].to(dev)
                xh = model(x, *scenario_tensors(sc, len(x), snr, dev), gen=gen)
                psnrs.append(psnr_per_image(xh, x).cpu())
    return float(torch.cat(psnrs).mean())


def train(cfg, seed):
    dev = get_device(cfg['device'])
    seed_everything(seed)
    d = run_dir(cfg, seed)
    x_train, x_val, _ = load_tensors(cfg)
    model = AEJSCC(cfg).to(dev)
    tr = cfg['train']
    opt = torch.optim.Adam(model.parameters(), lr=tr['lr'], betas=tuple(tr['betas']))
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=tr['lr_step_epochs'], gamma=tr['lr_gamma'])
    write_resolved_config(cfg, seed, d, dev, model)
    log_path = os.path.join(d, 'train_log.csv')
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'lr', 'train_mse', 'val_psnr_db', 'seconds'])
    gen_loader = torch.Generator().manual_seed(seed)
    best, best_epoch, bad = -1e9, 0, 0
    pa_train = cfg.get('pa_train') if cfg.get('pa_train', {}).get('model', 'none') != 'none' else None
    print(f'[train] {cfg["experiment"]} seed={seed} device={dev} params={count_params(model)} '
          f'n_train={len(x_train)} n_val={len(x_val)}')
    for epoch in range(1, tr['epochs'] + 1):
        model.train()
        t0, tot, cnt = time.time(), 0.0, 0
        perm = torch.randperm(len(x_train), generator=gen_loader)
        for it in range(0, len(perm) - tr['batch_size'] + 1, tr['batch_size']):
            x = x_train[perm[it:it + tr['batch_size']]].to(dev)
            if tr.get('hflip', False):
                flip = torch.rand(len(x), device=dev) < 0.5
                x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            snr, ch, kdb, v, cfo = sample_train_channel(len(x), cfg, dev)
            snr_in = snr + tr.get('snr_input_noise_db', 0.0) * torch.randn_like(snr)
            xh, z = model(x, snr, ch, kdb, v, cfo, snr_in_db=snr_in, pa=pa_train, return_z=True)
            loss = F.mse_loss(xh, x)
            if tr.get('papr_penalty', 0.0) > 0:
                loss = loss + tr['papr_penalty'] * F.relu(papr_db(z) - tr['papr_target_db']).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += F.mse_loss(xh.detach(), x).item() * len(x)
            cnt += len(x)
            if tr.get('max_iters_per_epoch') and it // tr['batch_size'] + 1 >= tr['max_iters_per_epoch']:
                break
        sched.step()
        val = validate(model, x_val, cfg, dev)
        lr = opt.param_groups[0]['lr']
        dt = time.time() - t0
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, f'{lr:.3e}', f'{tot / cnt:.6f}', f'{val:.4f}', f'{dt:.1f}'])
        print(f'  epoch {epoch:4d}  lr={lr:.2e}  train_mse={tot / cnt:.5f}  val_psnr={val:.3f} dB  {dt:.0f}s')
        if val > best + tr['early_stop_min_delta_db']:
            best, best_epoch, bad = val, epoch, 0
            torch.save(dict(state=model.state_dict(), epoch=epoch, val_psnr=val), os.path.join(d, 'model_best.pt'))
        else:
            bad += 1
            if tr['early_stop_patience'] and bad >= tr['early_stop_patience']:
                print(f'  early stop at epoch {epoch} (best {best:.3f} dB at epoch {best_epoch})')
                break
    torch.save(dict(state=model.state_dict(), epoch=epoch), os.path.join(d, 'model_last.pt'))
    upd = dict(best_epoch=best_epoch, best_val_psnr_db=best, last_epoch=epoch)
    update_summary(d, upd)
    return model


def write_resolved_config(cfg, seed, d, dev, model):
    import yaml
    meta = dict(seed=seed, config_sha256=config_hash(cfg), torch=str(torch.__version__), python=platform.python_version(),
                device=str(dev), device_name=(torch.cuda.get_device_name(dev) if dev.type == 'cuda'
                             else f'Apple {platform.machine()} (MPS)' if dev.type == 'mps' else platform.processor()),
                argv=' '.join(sys.argv), started=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(os.path.join(d, 'config_resolved.yaml'), 'w') as f:
        yaml.safe_dump(dict(meta=meta, config=cfg), f, sort_keys=False)
    update_summary(d, dict(params=count_params(model), macs=count_macs(model, cfg, dev),
                           complex_symbols=model.c_out // 2 * 64, n_pilots=cfg['phy']['n_pilots'],
                           cbr=model.c_out // 2 * 64 / 3072,
                           cbr_with_pilots=(model.c_out // 2 * 64 + cfg['phy']['n_pilots']) / 3072, **meta))


def update_summary(d, upd):
    p = os.path.join(d, 'summary.json')
    s = json.load(open(p)) if os.path.exists(p) else {}
    s.update(upd)
    json.dump(s, open(p, 'w'), indent=2, default=str)


# ==========================================================================================
# 8. Evaluation
# ==========================================================================================


def load_model(cfg, seed, dev, which='best'):
    m = AEJSCC(cfg).to(dev)
    src = cfg['eval'].get('model_from_experiment')                # evaluate a model trained by another config
    d = run_dir(dict(cfg, experiment=src), seed) if src else run_dir(cfg, seed)
    ck = torch.load(os.path.join(d, f'model_{which}.pt'), map_location=dev)
    m.load_state_dict(ck['state'])
    return m.eval()


@torch.no_grad()
def evaluate(cfg, seed):
    """Common random numbers: the channel generator is seeded by (channel_seed, scenario, snr, realization),
    so every model and every training seed sees the same fading, noise and CFO draws."""
    dev = get_device(cfg['device'])
    seed_everything(seed)
    d = run_dir(cfg, seed)
    model = load_model(cfg, seed, dev)
    _, _, x_test = load_tensors(cfg)
    ev = cfg['eval']
    bs = ev['batch_size']
    out = gzip.open(os.path.join(d, 'eval_images.csv.gz'), 'wt', newline='')
    w = csv.writer(out)
    w.writerow(['seed', 'scenario', 'snr_db', 'realization', 'image_idx', 'psnr_db', 'ssim'])
    summary = {}
    for si, sc in enumerate(ev['scenarios']):
        pa = sc.get('pa')
        for snr in ev['snr_db']:
            ps_all = []
            for r in range(ev['n_realizations']):
                gen = torch.Generator(device=dev).manual_seed(ev['channel_seed'] + 100_000 * si + 1000 * int(snr) + r)
                for i in range(0, len(x_test), bs):
                    x = x_test[i:i + bs].to(dev)
                    t = scenario_tensors(sc, len(x), snr, dev)
                    snr_in = t[0] + sc.get('snr_input_error_db', 0.0) * torch.randn(len(x), device=dev, generator=gen)
                    if sc.get('model') == 'legacy_qam16':
                        xh = legacy_qam16_baseline(x, snr, sc, gen=gen)
                    else:
                        xh = model(x, *t, snr_in_db=snr_in, pa=pa, gen=gen)
                    ps, ss = psnr_per_image(xh, x).cpu(), ssim_per_image(xh, x).cpu()
                    ps_all.append(ps)
                    for j in range(len(x)):
                        w.writerow([seed, sc['name'], snr, r, i + j, f'{ps[j]:.4f}', f'{ss[j]:.5f}'])
            key = '%s@%s' % (sc['name'], snr)
            summary[key] = float(torch.cat(ps_all).mean())
            print('  [eval] %-24s SNR=%5.1f dB  PSNR=%.3f dB' % (sc['name'], snr, summary[key]))
    out.close()
    latent_stats(model, x_test, cfg, dev, d)
    lat = latency(model, cfg, dev)
    update_summary(d, dict(latency_ms_per_image=lat, eval_mean_psnr=summary,
                           n_test_images=len(x_test), n_realizations=ev['n_realizations']))


@torch.no_grad()
def latent_stats(model, x_test, cfg, dev, d):
    stats, samples, paprs = {}, {}, {}
    x = x_test[:cfg['eval']['batch_size']].to(dev)
    for snr in cfg['eval']['snr_db']:
        z = model.encode(x, torch.full((len(x),), float(snr), device=dev))
        mag = torch.abs(z)
        pp = papr_db(z)
        stats[str(snr)] = dict(mag_mean=float(mag.mean()), mag_std=float(mag.std()), mag_max=float(mag.max()),
                               papr_db_mean=float(pp.mean()), papr_db_p99=float(torch.quantile(pp, 0.99)))
        samples[f'snr{int(snr)}'] = z[:16].flatten().cpu().numpy()
        paprs[f'snr{int(snr)}'] = pp.cpu().numpy()
    json.dump(stats, open(os.path.join(d, 'eval_latent.json'), 'w'), indent=2)
    np.savez(os.path.join(d, 'latent_samples.npz'), **samples)
    np.savez(os.path.join(d, 'papr_frames.npz'), **paprs)


@torch.no_grad()
def latency(model, cfg, dev, reps=50):
    bs = cfg['eval']['latency_batch_size']
    x = torch.rand(bs, 3, 32, 32, device=dev)
    t = scenario_tensors(dict(channel='rician', k_db=6, cfo_ppm=0.5), bs, 10.0, dev)
    sync = {'cuda': lambda: torch.cuda.synchronize(dev),
            'mps': lambda: torch.mps.synchronize()}.get(dev.type, lambda: None)
    res = {}
    for name, fn in [('encoder', lambda: model.encode(x, t[0])),
                     ('end_to_end_incl_channel', lambda: model(x, *t))]:
        for _ in range(5):
            fn()
        sync()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        res[name] = (time.perf_counter() - t0) / reps / bs * 1e3
    res['batch_size'] = bs
    return res


# ==========================================================================================
# 9. Report (tables and figures built from eval CSVs only)
# ==========================================================================================

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        15: 2.131, 20: 2.086, 25: 2.060, 29: 2.045, 30: 2.042}


def t975(df):
    if df <= 0:
        return float('nan')
    keys = sorted(T975)
    for k in keys:
        if df <= k:
            return T975[k]
    return 1.96


def read_eval(cfg, seeds):
    import pandas as pd
    frames = []
    for s in seeds:
        p = os.path.join(run_dir(cfg, s), 'eval_images.csv.gz')
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
        else:
            print(f'  [report] missing {p}; seed skipped')
    if not frames:
        raise SystemExit('no eval files found; run eval first')
    return pd.concat(frames, ignore_index=True)


def summarize(df, metric='psnr_db'):
    """Mean over images per (seed, scenario, snr); then mean and 95% t-CI over seeds.
    With a single seed, the CI is over channel realizations (draft-v1 convention) and says so."""
    per_seed = df.groupby(['scenario', 'snr_db', 'seed'])[metric].mean().reset_index()
    rows = []
    for (sc, snr), g in per_seed.groupby(['scenario', 'snr_db']):
        n = len(g)
        model_free = n > 1 and float(g[metric].std(ddof=1)) < 1e-9   # e.g. the separation baseline
        if model_free:
            sub = df[(df.scenario == sc) & (df.snr_db == snr) & (df.seed == g.seed.iloc[0])]
            ci = t975(len(sub) - 1) * sub[metric].std(ddof=1) / math.sqrt(len(sub))
            basis = f'{len(sub)} image-channel draws'
        elif n > 1:
            ci, basis = t975(n - 1) * g[metric].std(ddof=1) / math.sqrt(n), f'{n} seeds'
        else:
            sub = df[(df.scenario == sc) & (df.snr_db == snr)]
            pr = sub.groupby('realization')[metric].mean()
            m = len(pr)
            ci = t975(m - 1) * pr.std(ddof=1) / math.sqrt(m) if m > 1 else float('nan')
            basis = f'{m} channel realizations, 1 seed'
        rows.append(dict(scenario=sc, snr_db=snr, mean=g[metric].mean(), ci95=ci, basis=basis,
                         n_images=int(df[(df.scenario == sc) & (df.snr_db == snr)].image_idx.nunique())))
    import pandas as pd
    return pd.DataFrame(rows)


def ieee_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'lines.linewidth': 1.0, 'lines.markersize': 4,
                         'font.family': 'serif', 'pdf.fonttype': 42, 'axes.grid': True, 'grid.alpha': 0.3})
    return plt


MARKERS = ['o', 's', '^', 'D', 'v', 'x', '*', 'P', 'h']
LINES = ['-', '--', '-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1))]


def plot_curves(tab, scenarios, labels, path, ylabel='PSNR (dB)'):
    plt = ieee_style()
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    for i, (sc, lab) in enumerate(zip(scenarios, labels)):
        g = tab[tab.scenario == sc].sort_values('snr_db')
        if g.empty:
            continue
        ax.errorbar(g.snr_db, g['mean'], yerr=g.ci95.fillna(0), marker=MARKERS[i % 9], linestyle=LINES[i % 6],
                    color='k' if i == 0 else None, capsize=2, label=lab)
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(tab.snr_db.unique()))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def to_latex(tab, scenarios, labels, snrs, caption, label, path):
    lines = [r'\begin{table}[t]', r'\centering', rf'\caption{{{caption}}}', rf'\label{{{label}}}',
             r'\begin{tabular}{l' + 'c' * len(snrs) + '}', r'\hline',
             'Scenario & ' + ' & '.join(f'{s:g} dB' for s in snrs) + r' \\', r'\hline']
    for sc, lab in zip(scenarios, labels):
        cells = []
        for s in snrs:
            g = tab[(tab.scenario == sc) & (tab.snr_db == s)]
            if g.empty:
                cells.append('--')
            else:
                m, c = g['mean'].iloc[0], g.ci95.iloc[0]
                cells.append(f'{m:.2f}' + ('' if np.isnan(c) else rf' $\pm$ {c:.2f}'))
        lines.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\hline', r'\end{tabular}', r'\end{table}']
    open(path, 'w').write('\n'.join(lines) + '\n')


def report(cfg, seeds):
    out = os.path.join(cfg['output_root'], cfg['experiment'], 'report')
    os.makedirs(out, exist_ok=True)
    df = read_eval(cfg, seeds)
    seeds_found = sorted(df.seed.unique().tolist())
    snrs = cfg['eval']['snr_db']
    for metric in ('psnr_db', 'ssim'):
        tab = summarize(df, metric)
        tab.to_csv(os.path.join(out, f'summary_{metric}.csv'), index=False)
        for grp in cfg['report']['groups']:
            scs, labs = [g['scenario'] for g in grp['items']], [g['label'] for g in grp['items']]
            ylabel = 'PSNR (dB)' if metric == 'psnr_db' else 'SSIM'
            plot_curves(tab, scs, labs, os.path.join(out, f'{grp["name"]}_{metric}.pdf'), ylabel)
            bases = [tab[tab.scenario == sc_].basis.iloc[0] for sc_ in scs if (tab.scenario == sc_).any()]
            basis = bases[0] if bases else 'n/a'
            extra = sorted(set(b for b in bases if b != basis))
            if extra:
                basis += '; for rows that do not depend on the trained model, over ' + ', '.join(extra)
            to_latex(tab, scs, labs, snrs, f'{grp["caption"]} Mean {"PSNR (dB)" if metric == "psnr_db" else "SSIM"}'
                     f' $\\pm$ 95\\% CI over {basis}.', f'tab:{grp["name"]}_{metric}',
                     os.path.join(out, f'{grp["name"]}_{metric}.tex'))
    papr_ccdf(cfg, seeds_found, out)
    constellation(cfg, seeds_found[0], out)
    meta = [json.load(open(os.path.join(run_dir(cfg, s), 'summary.json'))) for s in seeds_found]
    json.dump(dict(seeds=seeds_found, per_seed=meta), open(os.path.join(out, 'runs_meta.json'), 'w'), indent=2,
              default=str)
    print(f'[report] {len(seeds_found)} seed(s) -> {out}')


def papr_ccdf(cfg, seeds, out):
    plt = ieee_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, snr in enumerate(cfg['eval']['snr_db']):
        vals = np.concatenate([np.load(os.path.join(run_dir(cfg, s), 'papr_frames.npz'))[f'snr{int(snr)}']
                               for s in seeds])
        xs = np.sort(vals)
        ax.semilogy(xs, 1 - np.arange(len(xs)) / len(xs), linestyle=LINES[i % 6], label=f'SNR {snr:g} dB')
    ax.set_xlabel('PAPR$_0$ (dB)')
    ax.set_ylabel('CCDF  Pr(PAPR > PAPR$_0$)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'papr_ccdf.pdf'))
    plt.close(fig)


def constellation(cfg, seed, out):
    plt = ieee_style()
    z = np.load(os.path.join(run_dir(cfg, seed), 'latent_samples.npz'))
    want = [k for k in ('snr0', 'snr10', 'snr20') if k in z.files]
    keys = want if len(want) == 3 else z.files[:3]
    fig, axes = plt.subplots(1, len(keys), figsize=(7.16, 2.3), sharex=True, sharey=True)
    lim = max(float(np.abs(z[k]).max()) for k in keys) * 1.05
    for ax, k in zip(np.atleast_1d(axes), keys):
        ax.hexbin(z[k].real, z[k].imag, gridsize=40, extent=(-lim, lim, -lim, lim), cmap='Greys', mincnt=1)
        ax.set_title(f'SNR = {k[3:]} dB')
        ax.set_xlabel('In-phase')
        ax.set_aspect('equal')
    np.atleast_1d(axes)[0].set_ylabel('Quadrature')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'constellation.pdf'))
    plt.close(fig)


def report_cbr(cfg_paths, seeds):
    import pandas as pd
    rows = []
    for p in cfg_paths:
        cfg = load_config(p)
        df = read_eval(cfg, seeds)
        tab = summarize(df[df.scenario == cfg['report']['cbr_scenario']])
        tab['c_out'] = cfg['model']['c_out']
        tab['cbr'] = cfg['model']['c_out'] // 2 * 64 / 3072
        rows.append(tab)
    tab = pd.concat(rows)
    out = os.path.join(load_config(cfg_paths[0])['output_root'], 'cbr_report')
    os.makedirs(out, exist_ok=True)
    tab.to_csv(os.path.join(out, 'cbr_psnr.csv'), index=False)
    plt = ieee_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, (c, g) in enumerate(tab.groupby('c_out')):
        g = g.sort_values('snr_db')
        ax.errorbar(g.snr_db, g['mean'], yerr=g.ci95.fillna(0), marker=MARKERS[i], linestyle=LINES[i], capsize=2,
                    label=f'$C_{{out}}$ = {c} (CBR = 1/{round(1 / g.cbr.iloc[0])})')
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('PSNR (dB)')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'cbr_psnr.pdf'))
    plt.close(fig)
    print(f'[report-cbr] -> {out}')


# ==========================================================================================
# 10. Smoke test and CLI
# ==========================================================================================


def smoke(args):
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(os.path.join(here, 'configs', 'main.yaml'))
    cfg = deep_update(cfg, dict(
        experiment='smoke', device=args.device or 'cpu', output_root=args.output_root or os.path.join(here, 'runs'),
        data=dict(name='synthetic', synthetic_n_train=512, synthetic_n_val=64, synthetic_n_test=64),
        train=dict(epochs=2, batch_size=64, max_iters_per_epoch=4, early_stop_patience=0),
        eval=dict(n_realizations=2, batch_size=64, latency_batch_size=64)))
    for s in (0, 1):
        train(cfg, s)
        evaluate(cfg, s)
    report(cfg, [0, 1])
    # determinism check: same seed must reproduce the same eval file
    a = open_eval_hash(cfg, 0)
    train(cfg, 0)
    evaluate(cfg, 0)
    b = open_eval_hash(cfg, 0)
    print(f'[smoke] determinism (seed 0 twice): {"OK" if a == b else "MISMATCH"}')
    print('[smoke] done. Results on synthetic data are NOT research results.')


def open_eval_hash(cfg, seed):
    with gzip.open(os.path.join(run_dir(cfg, seed), 'eval_images.csv.gz'), 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['smoke', 'train', 'eval', 'run', 'report', 'report-cbr'])
    p.add_argument('--config')
    p.add_argument('--configs', help='comma list for report-cbr')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--seeds', default=None, help='comma list, e.g. 0,1,2,3,4 (default: config seeds)')
    p.add_argument('--device', default=None)
    p.add_argument('--output_root', default=None)
    a = p.parse_args(argv)
    if a.command == 'smoke':
        return smoke(a)
    if a.command == 'report-cbr':
        cfg0 = load_config(a.configs.split(',')[0])
        seeds = [int(s) for s in a.seeds.split(',')] if a.seeds else cfg0['seeds']
        return report_cbr(a.configs.split(','), seeds)
    cfg = load_config(a.config)
    if a.device:
        cfg['device'] = a.device
    if a.output_root:
        cfg['output_root'] = a.output_root
    seeds = [int(s) for s in a.seeds.split(',')] if a.seeds else cfg['seeds']
    if a.command == 'train':
        train(cfg, a.seed)
    elif a.command == 'eval':
        evaluate(cfg, a.seed)
    elif a.command == 'run':
        for s in seeds:
            train(cfg, s)
            evaluate(cfg, s)
        report(cfg, seeds)
    elif a.command == 'report':
        report(cfg, seeds)


if __name__ == '__main__':
    main()
