#!/usr/bin/env python
"""Cheap, local (CPU, small-grid, few-epoch) pilot to test directionally
whether eta-mirror data augmentation (train also on a flipped-eta,
negated-vz copy of each event) reduces the FNO's systematic v_z
eta-asymmetry bias found in CURRENT_MODEL_STATUS.md / the bank-playback
bulk diagnostics, BEFORE committing to a full Lambda Cloud retrain.

NOT a production-architecture run: cropped transverse grid, short tau
window, small hidden_channels/n_modes, 8 training events, so this is
purely a go/no-go signal on the augmentation mechanism, not a deployable
checkpoint. Evaluates directly in Python (no TorchScript export, no
JETSCAPE/hydro rollout needed) since the quantity of interest -- the
model's own predicted v_z(eta) field -- is available straight from a
forward pass on held-out validation events.

Usage:
    python pilot_vz_symmetry_check.py --augment 0 --out pilot_baseline
    python pilot_vz_symmetry_check.py --augment 1 --out pilot_augmented
"""
import argparse
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "/home/jetscape-user/FNO4d/loc_libs")
from read_3d_root import read_3d_data
from norm_utils import build_normalizer
from masked_loss import TailMaskedLoss
from neuralop.models import FNO
from neuralop import H1Loss

TRAIN_ROOT = "/home/jetscape-user/rootfiles/AuAu_50ev_20_30_eta4_n65_symgrid.root"
VALID_ROOT = "/home/jetscape-user/rootfiles/AuAu_valid20ev_20_30_eta4_n65_symgrid.root"
VZ_CHANNEL = 3  # order after drop_channels=[1]: [energy_density, vx, vy, vz]
ETA_AXIS_IN_EVENT = 2  # per-event array (channels, nx, ny, neta, tau) -> neta is axis 2... see note below


def eta_mirror(event):
    """event: (channels, nx, ny, neta, tau). Flip eta axis, negate vz channel.
    Physical eta-reflection: vz -> -vz; energy density/vx/vy unchanged."""
    mirrored = event[:, :, :, ::-1, :].copy()
    mirrored[VZ_CHANNEL] = -mirrored[VZ_CHANNEL]
    return mirrored


class PilotDataset(Dataset):
    def __init__(self, data):
        self.data = data
        self.time_steps = data.shape[-1]

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        ev = self.data[idx]
        x = np.repeat(ev[:, :, :, :, :1], self.time_steps - 1, axis=-1)
        y = ev[:, :, :, :, 1:self.time_steps]
        return torch.FloatTensor(x), torch.FloatTensor(y)


def run_one_seed(seed, arr_train, arr_eval, eta_grid, args, tag):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if args.augment:
        mirrored = np.stack([eta_mirror(arr_train[i]) for i in range(arr_train.shape[0])], axis=0)
        arr_train_final = np.concatenate([arr_train, mirrored], axis=0)
    else:
        arr_train_final = arr_train

    n_features = arr_train_final.shape[1]
    train_loader = DataLoader(PilotDataset(arr_train_final), batch_size=1, shuffle=True)

    model = FNO(in_channels=n_features, out_channels=n_features,
                n_modes=args.n_modes, hidden_channels=args.hidden_channels,
                projection_channel_ratio=2)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.n_epochs)
    loss_fn = TailMaskedLoss(H1Loss(d=4))

    t0 = time.perf_counter()
    for epoch in range(args.n_epochs):
        model.train()
        epoch_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            y_pred = model(x)
            loss = loss_fn(y_pred, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        if epoch % 10 == 0 or epoch == args.n_epochs - 1:
            print(f"[{tag}] epoch {epoch}: avg_loss={epoch_loss / len(train_loader):.4f}  "
                  f"elapsed={time.perf_counter() - t0:.1f}s")

    # --- evaluate on held-out validation events, directly in Python ---
    model.eval()
    eval_loader = DataLoader(PilotDataset(arr_eval), batch_size=1, shuffle=False)

    fno_vz_per_event = []
    gt_vz_per_event = []
    with torch.no_grad():
        for x, y in eval_loader:
            y_pred = model(x)
            # average over x,y (transverse) and over all predicted tau steps,
            # for a smooth per-eta estimate from this small/noisy pilot model
            fno_vz = y_pred[0, VZ_CHANNEL].mean(dim=(0, 1, -1)).numpy()  # (neta,)
            gt_vz = y[0, VZ_CHANNEL].mean(dim=(0, 1, -1)).numpy()
            fno_vz_per_event.append(fno_vz)
            gt_vz_per_event.append(gt_vz)
    fno_vz_per_event = np.array(fno_vz_per_event)
    gt_vz_per_event = np.array(gt_vz_per_event)

    fno_mean = fno_vz_per_event.mean(axis=0)
    gt_mean = gt_vz_per_event.mean(axis=0)
    diff = fno_mean - gt_mean
    idx_p2 = np.argmin(np.abs(eta_grid - 2.0))
    idx_m2 = np.argmin(np.abs(eta_grid - (-2.0)))
    print(f"[{tag}] eta={eta_grid[idx_m2]:+.2f}: diff={diff[idx_m2]:+.5f}   "
          f"eta={eta_grid[idx_p2]:+.2f}: diff={diff[idx_p2]:+.5f}   "
          f"mean|diff|={np.abs(diff).mean():.5f}")

    np.savez(f"{tag}.npz", eta_grid=eta_grid, fno_mean=fno_mean, gt_mean=gt_mean,
             fno_vz_per_event=fno_vz_per_event, gt_vz_per_event=gt_vz_per_event,
             n_params=n_params, augment=args.augment)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--augment", type=int, required=True, choices=[0, 1])
    p.add_argument("--n-train-events", type=int, default=8)
    p.add_argument("--n-eval-events", type=int, default=8)
    p.add_argument("--nx-crop", type=int, default=24)
    p.add_argument("--n-tau", type=int, default=30)
    p.add_argument("--hidden-channels", type=int, default=8)
    p.add_argument("--n-modes", type=int, nargs=4, default=[10, 10, 16, 8])
    p.add_argument("--n-epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=8e-3)
    p.add_argument("--seeds", type=str, default="0",
                    help="comma-separated list of seeds, e.g. '0,1,2,3'")
    p.add_argument("--out-prefix", required=True,
                    help="per-seed output is <out-prefix>_seed<N>.npz")
    args = p.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    full_nx = 64
    lo = (full_nx - args.nx_crop) // 2
    hi = lo + args.nx_crop
    xyslice = slice(lo, hi)
    tauslice = slice(None, args.n_tau)

    read_kwargs = dict(xyslice=xyslice, etaslice=None, tauslice=tauslice,
                        min_ntau_freezeout=None, drop_channels=[1], dtype=np.float32)

    t0 = time.perf_counter()
    train_data = read_3d_data(TRAIN_ROOT, nevents=args.n_train_events, choose_ntau=args.n_tau, **read_kwargs)
    eval_data = read_3d_data(VALID_ROOT, nevents=args.n_eval_events, choose_ntau=args.n_tau, **read_kwargs)
    print(f"[{args.out_prefix}] data load: {time.perf_counter() - t0:.1f}s, "
          f"train shape {train_data['arr'].shape}, eval shape {eval_data['arr'].shape} "
          f"(loaded ONCE, reused across all {len(seeds)} seeds)")

    normalizer = build_normalizer({"name": "etau75_3d", "alpha": 1.0},
                                   {k: train_data[k] for k in ("tau_min", "dtau", "eta_min", "deta")})
    arr_train = normalizer.fit_transform(train_data["arr"])
    arr_eval = normalizer.transform(eval_data["arr"])

    neta = arr_eval.shape[4]  # (events, channels, nx, ny, neta, tau)
    eta_grid = eval_data["eta_min"] + eval_data["deta"] * np.arange(neta)

    if args.augment:
        print(f"[{args.out_prefix}] augmented: {arr_train.shape[0]} real -> "
              f"{2 * arr_train.shape[0]} training samples (real + eta-mirrored)")

    for seed in seeds:
        t0 = time.perf_counter()
        tag = f"{args.out_prefix}_seed{seed}"
        run_one_seed(seed, arr_train, arr_eval, eta_grid, args, tag)
        print(f"[{tag}] done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
