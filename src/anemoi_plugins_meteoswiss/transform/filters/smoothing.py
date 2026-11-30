import fnmatch
import logging
import time

import earthkit.data as ekd
import numpy as np
import torch
import torch.nn.functional as F
from anemoi.transform.fields import new_field_from_numpy
from anemoi.transform.fields import new_fieldlist_from_list
from anemoi.transform.filter import Filter
from scipy.ndimage import gaussian_filter

LOG = logging.getLogger(__name__)


class GaussianSmoother(Filter):
    """Smooth selected fields on a regular lat-lon grid with a Gaussian kernel.

    NaN values are handled via the weighted-normalisation trick: both the data
    and a binary validity mask are convolved, then the ratio is taken so that
    NaN cells do not contaminate their neighbours.

    Parameters
    ----------
    sigma:
        Standard deviation of the Gaussian kernel in grid cells.
    params:
        Names (or glob patterns, e.g. ``z_*``) of the parameters to smooth.
        If omitted, all fields are smoothed.
    """

    def __init__(self, sigma: float, params: list[str] | None = None, device: str | None = None, fields_per_chunk: int = 16):
        self.sigma = sigma
        self.params = list(params) if params is not None else None
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.fields_per_chunk = fields_per_chunk

    def matches(self, name: str | None) -> bool:
        if self.params is None:
            return True
        if name is None:
            return False
        return any(fnmatch.fnmatch(name, pat) for pat in self.params)

    def _blur(self, x: torch.Tensor) -> torch.Tensor:
        """Separable Gaussian blur over every spatial axis of ``x`` with shape (n, *spatial).

        Like ``scipy.ndimage.gaussian_filter``, this works for any number of spatial
        axes, e.g. (n, ny, nx) on a regular grid or (n, npoints) for flattened fields.

        NOTE: in anemoi-inference post-processing, fields arrive flattened as (npoints,),
        so the blur runs along the flattened point order rather than in 2D. On a regular
        grid this smooths only along x and bleeds across row boundaries; on an unstructured
        grid, adjacent indices need not be spatial neighbours. This matches the previous
        scipy-based behaviour and is kept for output consistency; reshaping to (ny, nx)
        from the grid info would give true 2D smoothing.
        """
        k, r = _gaussian_kernel1d(self.sigma, dtype=x.dtype, device=x.device)
        k = k.view(1, 1, -1)
        for dim in range(1, x.dim()):
            moved = x.movedim(dim, -1)
            shape = moved.shape
            flat = moved.reshape(-1, 1, shape[-1])  # (batch, 1, L): conv1d wants a channel axis
            flat = F.conv1d(_symmetric_pad(flat, r, 2), k)
            x = flat.reshape(shape).movedim(-1, dim)
        return x

    def _smooth_batch(self, values: np.ndarray) -> np.ndarray:
        """NaN-aware smoothing of a batch of fields with shape (n, *spatial)."""
        v = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float64)).to(self.device)
        nan_mask = torch.isnan(v)
        with torch.no_grad():
            if not nan_mask.any():
                out = self._blur(v)
            else:
                filled = torch.where(nan_mask, 0.0, v)
                weight = (~nan_mask).to(v.dtype)
                num, norm = self._blur(filled), self._blur(weight)
                out = torch.where(norm > 0, num / norm, torch.nan)
        return out.cpu().numpy()

    def forward(self, data: ekd.FieldList) -> ekd.FieldList:
        # TEMP timing instrumentation: remove once the bottleneck is identified.
        t0 = time.perf_counter()
        t_load = t_smooth = t_build = 0.0
        fields = list(data)
        result = list(fields)  # non-matching fields pass through untouched
        idx = [i for i, f in enumerate(fields) if self.matches(f.metadata("param"))]
        t_select = time.perf_counter() - t0
        for start in range(0, len(idx), self.fields_per_chunk):
            chunk = idx[start : start + self.fields_per_chunk]
            t = time.perf_counter()
            arr = np.stack([fields[i].to_numpy(flatten=True).reshape(fields[i].shape) for i in chunk])
            t_load += time.perf_counter() - t
            t = time.perf_counter()
            smoothed = self._smooth_batch(arr)  # includes H2D/D2H copies; .cpu() syncs the GPU
            t_smooth += time.perf_counter() - t
            t = time.perf_counter()
            for i, s in zip(chunk, smoothed):
                result[i] = new_field_from_numpy(s.ravel(), template=fields[i])
            t_build += time.perf_counter() - t
        t = time.perf_counter()
        out = new_fieldlist_from_list(result)
        t_final = time.perf_counter() - t
        LOG.info(
            "GaussianSmoother timing [%s]: %d/%d fields, shape=%s | total %.3fs = select %.3fs + "
            "to_numpy/stack %.3fs + smooth %.3fs + new_field %.3fs + new_fieldlist %.3fs",
            self.device,
            len(idx),
            len(fields),
            fields[idx[0]].shape if idx else None,
            time.perf_counter() - t0,
            t_select,
            t_load,
            t_smooth,
            t_build,
            t_final,
        )
        return out


def _gaussian_kernel1d(sigma: float, truncate: float = 4.0, dtype=torch.float64, device="cpu"):
    """Normalised 1D Gaussian kernel matching scipy.ndimage's radius convention."""
    r = int(truncate * sigma + 0.5)
    x = torch.arange(-r, r + 1, dtype=dtype, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


def _symmetric_pad(x: torch.Tensor, r: int, dim: int) -> torch.Tensor:
    """Pad like scipy mode="reflect" (edge sample repeated). Assumes r <= x.size(dim)."""
    if r == 0:
        return x
    n = x.size(dim)
    left = x.narrow(dim, 0, r).flip(dim)
    right = x.narrow(dim, n - r, r).flip(dim)
    return torch.cat([left, x, right], dim=dim)
