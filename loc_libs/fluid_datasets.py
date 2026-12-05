import numpy as np
import torch
from torch.utils.data import Dataset

# RootBulkWriter.cc's fixed per-event write order, before any drop_channels.
FULL_CHANNEL_ORDER = ['energy_density', 'temperature', 'vx', 'vy', 'vz']


def vz_index_after_drop(drop_channels):
    """Index of the vz channel in an array that has already had
    drop_channels removed (see read_3d_data's drop_channels kwarg) -- e.g.
    drop_channels=[1] (temperature) shifts vz from index 4 to index 3.
    Needed by eta-mirror augmentation (FluidDataset's eta_mirror_augment),
    which must negate the right channel regardless of which channels were
    dropped upstream.
    """
    full_vz_idx = FULL_CHANNEL_ORDER.index('vz')
    if not drop_channels:
        return full_vz_idx
    if full_vz_idx in drop_channels:
        raise ValueError("vz itself is in drop_channels -- eta-mirror augmentation "
                          "has nothing to negate and should not be enabled")
    dropped_before = sum(1 for d in drop_channels if d < full_vz_idx)
    return full_vz_idx - dropped_before


# ---------------------------------------------------------------------------
# Helper shared by both base classes
# ---------------------------------------------------------------------------
def _repeat_first_tau(ev, time_steps):
    """Return (x, y) pair from a single event array (..., ntau)."""
    x = np.repeat(ev[..., :1], time_steps - 1, axis=-1)
    y = ev[..., 1:time_steps]
    return x, y


def worker_init_fn(_worker_id):
    """DataLoader worker init that drops any inherited lazy file handles.

    h5py/uproot handles must not be shared across fork().  The lazy sources
    (MultiH5Array, DownsampledArrayView) already key their handle cache by pid,
    so a forked worker reopens its own handles transparently — this hook is a
    belt-and-suspenders measure that clears any cache the worker inherited from
    the parent process before the first read.

    Pass as ``DataLoader(..., worker_init_fn=worker_init_fn)``.  Safe to use
    with num_workers=0 (it is never called) and with eager ndarray sources
    (which expose no reset_handles()).
    """
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    src = getattr(info.dataset, 'data', None)
    # unwrap DownsampledArrayView -> base, and reset both levels if present
    for obj in (src, getattr(src, '_base', None)):
        if obj is not None and hasattr(obj, 'reset_handles'):
            obj.reset_handles()


class _FluidDatasetBase(Dataset):
    """Shared logic for fluid-simulation datasets backed by a materialised ndarray.

    Layout: (events, channels, x, y, eta, tau).
    Returns the first tau step repeated as input x and steps 1..T-1 as target y.
    Subclasses implement _to_tensor() to control the return type.

    Parameters
    ----------
    eta_mirror_augment : bool
        When True, doubles the effective dataset: index >= n_samples returns
        a lazily-computed eta-reflected copy of event (idx - n_samples) --
        eta axis flipped, vz channel negated, every other channel
        unchanged. Motivated by a found, reproducible FNO v_z bias that is
        the same sign/shape regardless of whether the model was trained on
        or held out from a given event (see CURRENT_MODEL_STATUS.md and
        FNO_VZ_BIAS_INVESTIGATION.md) -- this augmentation can only remove
        bias tied to the model's own treatment of +eta vs -eta, since it
        never constrains any single prediction (unlike an explicit
        eta-symmetry loss term, which risks fighting genuine per-event
        directed-flow fluctuation -- see the pilot comparison that
        motivated choosing augmentation over a loss penalty).
        The mirrored copy is computed on the fly in __getitem__, never
        materialised for the full dataset at once, so this does not double
        the resident size of the (potentially host-RAM-bound) master array.
        Must only be used on the TRAINING dataset, never on eval/test data
        -- evaluation should reflect genuine, unaugmented events.
    vz_channel : int or None
        Index of the vz channel in `data` (after any drop_channels has
        already been applied upstream) -- required when
        eta_mirror_augment=True. See fluid_datasets.vz_index_after_drop().
    """

    def __init__(self, data, eta_mirror_augment=False, vz_channel=None):
        self.data = data
        self.time_steps = data.shape[-1]
        self.n_samples = data.shape[0]
        self.eta_mirror_augment = eta_mirror_augment
        self.vz_channel = vz_channel
        if eta_mirror_augment and vz_channel is None:
            raise ValueError("eta_mirror_augment=True requires vz_channel to be set")
        aug_msg = (f' (eta-mirror augmentation ON -> {2 * self.n_samples} effective samples,'
                   f' vz_channel={vz_channel})' if eta_mirror_augment else '')
        print("Numpy data shape: ", data.shape, aug_msg)

    def __len__(self):
        return 2 * self.n_samples if self.eta_mirror_augment else self.n_samples

    def _eta_mirror(self, ev):
        """ev: (channels, x, y, eta, tau). Flip eta axis, negate vz channel --
        physical eta-reflection (vz -> -vz; energy density/vx/vy unchanged)."""
        mirrored = ev[:, :, :, ::-1, :].copy()
        mirrored[self.vz_channel] = -mirrored[self.vz_channel]
        return mirrored

    def __getitem__(self, idx):
        if self.eta_mirror_augment and idx >= self.n_samples:
            ev = self._eta_mirror(self.data[idx - self.n_samples])
        else:
            ev = self.data[idx]
        x_initial = ev[:, :, :, :, :1]
        x = np.repeat(x_initial, self.time_steps - 1, axis=-1)
        y = ev[:, :, :, :, 1:self.time_steps]
        return {'x': self._to_tensor(x), 'y': self._to_tensor(y)}

    def _to_tensor(self, arr):
        raise NotImplementedError

    def values(self):
        return self.data.shape


class FluidDataset(_FluidDatasetBase):
    """PyTorch variant — returns torch.FloatTensor."""

    def _to_tensor(self, arr):
        return torch.FloatTensor(arr)


class FluidDatasetMLX(_FluidDatasetBase):
    """MLX variant — returns float32 numpy arrays (MLX Trainer converts to mx.array)."""

    def _to_tensor(self, arr):
        return arr.astype(np.float32)


# ---------------------------------------------------------------------------
# HDF5 / lazy-array variants
# ---------------------------------------------------------------------------

class _FluidDatasetH5Base(Dataset):
    """Base class for datasets backed by an ndarray or MultiH5Array.

    Supports on-demand reads via index remapping and optional per-event
    spatial slicing — so train/val splits and axis trimming do not require
    materialising extra copies of the full array.

    Parameters
    ----------
    data       : ndarray or MultiH5Array
                  Full event array with shape (nevents, nFeatures, nx, ny, neta, ntau).
    indices    : array-like or None
                  Global event indices to expose.  None = all events.
                  Pass np.arange(n_train) / np.arange(n_train, n_total) to express
                  train/val splits without slicing the source array.
    xyslice    : slice or None
                  Applied to both nx and ny axes of each event.  None = no trim.
    etaslice   : slice or None
                  Applied to the neta axis of each event.  None = no trim.
    tauslice   : slice or None
                  Applied to the ntau axis of each event.  None = no trim.
    normalizer : Normalizer or None
                  When set, normalizer.transform(ev) is applied per event inside
                  __getitem__.  Use this in lazy mode so the transform runs on
                  each disk-read batch rather than on the full array up-front.
                  For eager mode (full array already normalised), leave as None.
    """

    def __init__(self, data, indices=None, xyslice=None, etaslice=None, tauslice=None, normalizer=None):
        self.data        = data
        self.indices     = np.asarray(indices, dtype=np.intp) if indices is not None else None
        self.xyslice     = xyslice  if xyslice  is not None else slice(None)
        self.etaslice    = etaslice if etaslice is not None else slice(None)
        self.tauslice    = tauslice if tauslice is not None else slice(None)
        self._normalizer = normalizer if (normalizer is not None and
                                          getattr(normalizer, 'name', 'none') != 'none') else None
        self.n_samples   = len(indices) if indices is not None else len(data)
        sample           = self._get_raw(0)
        self.time_steps  = sample.shape[-1]
        print(f'{type(self).__name__}: n_samples={self.n_samples}  event_shape={sample.shape}')

    def _get_raw(self, local_idx):
        gi = int(self.indices[local_idx]) if self.indices is not None else local_idx
        ev = self.data[gi]   # (nFeatures, nx, ny, neta, ntau)
        ev = ev[:, self.xyslice, self.xyslice, self.etaslice, self.tauslice]
        if self._normalizer is not None:
            ev = self._normalizer.transform(ev[np.newaxis])[0]
        return ev

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        ev = self._get_raw(idx)
        x, y = _repeat_first_tau(ev, self.time_steps)
        return {'x': self._to_tensor(x), 'y': self._to_tensor(y)}

    def _to_tensor(self, arr):
        raise NotImplementedError

    def values(self):
        return self.data.shape


class FluidDatasetH5(_FluidDatasetH5Base):
    """PyTorch variant for HDF5/lazy data — returns torch.FloatTensor."""

    def _to_tensor(self, arr):
        return torch.FloatTensor(arr)


class FluidDatasetH5MLX(_FluidDatasetH5Base):
    """MLX variant for HDF5/lazy data — returns float32 numpy arrays."""

    def _to_tensor(self, arr):
        return arr.astype(np.float32)
