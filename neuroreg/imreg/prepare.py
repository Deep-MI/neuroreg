"""Shared preparation of an image pair for the voxel-space registration pyramids.

Both voxel-space optimizers, the IRLS pyramid behind :func:`neuroreg.robreg` and
the gradient-descent pyramid behind ``coreg(method="gd")``, work on voxel to
voxel transforms between two grids and, in symmetric mode, on their matrix
square root. They therefore need the same grid preparation before optimizing,
done once here as FreeSurfer's ``Registration::setSourceAndTarget`` does it:

1. Reorder the source voxel axes to fit the target (``reorientSource``), so the
   starting voxel transform is close to the identity and never has a negative
   determinant, which no rigid update or square root can represent.
2. Optionally resample both images to an isotropic grid; in symmetric mode both
   take the larger size per axis, so the halfway images share one lattice and
   swapping source and target sees the same voxels.
3. Leave voxels outside an image's own field of view at zero instead of
   smeared edge values.

The returned voxel transforms lead back to the caller's original grids, so a
result found on the prepared grids converts back in one step.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..image.map import map_r2r, resample_isotropic_tensor

logger = logging.getLogger(__name__)


@dataclass
class PreparedPair:
    """An image pair on the grids the optimizer works on.

    Attributes
    ----------
    src, trg : Tensor
        Prepared source and target volumes.
    src_mask, trg_mask : Tensor or None
        Binary masks on the prepared grids.
    src_affine, trg_affine : Tensor
        Voxel-to-RAS affines of the prepared grids (float64).
    src_to_original, trg_to_original : Tensor
        Prepared to original voxel transforms of each image (float64).
    initial_v2v : Tensor or None
        The initial source to target voxel transform on the prepared grids.
    isosize : float or None
        Isotropic voxel size used, or ``None`` without isotropic resampling.
    """

    src: Tensor
    trg: Tensor
    src_mask: Tensor | None
    trg_mask: Tensor | None
    src_affine: Tensor
    trg_affine: Tensor
    src_to_original: Tensor
    trg_to_original: Tensor
    initial_v2v: Tensor | None
    isosize: float | None

    def to_original_v2v(self, v2v: Tensor) -> Tensor:
        """Convert a source to target voxel transform on the prepared grids to the original grids.

        Parameters
        ----------
        v2v : Tensor
            ``4 x 4`` voxel transform between the prepared grids.

        Returns
        -------
        Tensor
            The same transform between the original grids, in the dtype of ``v2v``.
        """
        src_to = self.src_to_original.to(device=v2v.device)
        trg_to = self.trg_to_original.to(device=v2v.device)
        return (trg_to @ v2v.double() @ torch.inverse(src_to)).to(dtype=v2v.dtype)


def isotropic_shape(shape: Any, affine: np.ndarray, isosize: float) -> tuple[int, int, int]:
    """Return the isotropic grid size covering an image's field of view.

    FreeSurfer's ``MyMRI::findRightSize``; the ``1e-4`` keeps floating point
    noise from adding a phantom voxel when the field of view is a whole number
    of isotropic voxels.

    Parameters
    ----------
    shape : sequence of int
        Image shape (the first three entries are used).
    affine : numpy.ndarray
        ``4 x 4`` voxel-to-RAS affine.
    isosize : float
        Isotropic voxel size in millimeters.

    Returns
    -------
    tuple of int
        Isotropic grid shape.
    """
    zooms = np.linalg.norm(np.asarray(affine, dtype=np.float64)[:3, :3], axis=0)
    dims = [max(1, int(np.ceil(int(s) * z / isosize - 1e-4))) for s, z in zip(tuple(shape)[:3], zooms, strict=True)]
    return dims[0], dims[1], dims[2]


def resample_isotropic_padded(
    image: Tensor, affine: np.ndarray, isosize: float, shape: tuple[int, int, int]
) -> tuple[Tensor, Tensor, Tensor]:
    """Resample to an isotropic grid of ``shape``, zero outside the image's own field of view.

    The border padding keeps the spline's value just past the field of view,
    as FreeSurfer does, but a grid padded to the other image's size would
    otherwise fill whole slabs with smeared edge intensities that look like
    structure. Voxels whose nearest source voxel lies outside the image are
    therefore set to zero.

    Parameters
    ----------
    image : Tensor
        Volume to resample.
    affine : numpy.ndarray
        Its voxel-to-RAS affine.
    isosize : float
        Isotropic voxel size in millimeters.
    shape : tuple of int
        Output grid shape, centered on the image center.

    Returns
    -------
    data : Tensor
        Resampled volume.
    iso_affine : Tensor
        Voxel-to-RAS affine of the isotropic grid.
    rvox : Tensor
        Isotropic to original voxel transform.
    """
    resampled, iso_affine, rvox = resample_isotropic_tensor(
        image, affine, isosize, out_shape=shape, mode="cubic", padding_mode="border"
    )
    if shape != isotropic_shape(image.shape, affine, isosize):
        inside, _, _ = resample_isotropic_tensor(
            torch.ones_like(image, dtype=torch.float32),
            affine,
            isosize,
            out_shape=shape,
            mode="nearest",
            padding_mode="zeros",
        )
        resampled = resampled * inside.to(dtype=resampled.dtype)
    return resampled, iso_affine, rvox


def source_axis_order(v2v: np.ndarray) -> list[int]:
    """Return FreeSurfer's signed 1-based target axis for each source voxel axis.

    Port of the axis choice in ``Registration::reorientSource``: each source
    axis goes to the target axis it is most aligned with in the source to
    target voxel transform, with the sign of that alignment, and conflicts are
    resolved as FreeSurfer does.

    Parameters
    ----------
    v2v : numpy.ndarray
        Source to target voxel transform.

    Returns
    -------
    list of int
        Signed 1-based target axis per source axis; ``[1, 2, 3]`` when the axes
        already match.
    """
    m = np.asarray(v2v, dtype=np.float64)[:3, :3]

    def signed(axis: int, column: int) -> int:
        return -axis if m[axis - 1, column] < 0.0 else axis

    axes = [signed(int(np.argmax(np.abs(m[:, column]))) + 1, column) for column in range(3)]
    if abs(axes[0]) * abs(axes[1]) * abs(axes[2]) != 6:
        xd, yd, zd = (abs(a) for a in axes)
        if xd == 2 and yd == 1:
            axes[2] = signed(3, 2)
        elif xd == 3 and zd == 1:
            axes[1] = signed(2, 1)
        elif yd == 3 and zd == 2:
            axes[0] = signed(1, 0)
        else:
            axes = [signed(1, 0), signed(2, 1), signed(3, 2)]
    return axes


def reorient_source(
    src: Tensor,
    src_mask: Tensor | None,
    src_affine: np.ndarray,
    trg_affine: np.ndarray,
    initial_v2v: np.ndarray | None,
) -> tuple[Tensor, Tensor | None, np.ndarray, np.ndarray | None, np.ndarray]:
    """Reorder the source voxel axes to match the target, as FreeSurfer does.

    Port of ``Registration::reorientSource``: the source axes are permuted and
    flipped so that the starting voxel to voxel transform (the explicit
    initialization, else the headers) is close to the identity. Without this a
    source and target of opposite handedness (LIA against RAS) give a voxel
    transform with a negative determinant, which no rigid update, and in
    particular not the symmetric halfway square root, can represent.

    Parameters
    ----------
    src : Tensor
        Source volume.
    src_mask : Tensor or None
        Source mask on the source grid.
    src_affine, trg_affine : numpy.ndarray
        Voxel-to-RAS affines.
    initial_v2v : numpy.ndarray or None
        Initial source to target voxel transform, else the headers are used.

    Returns
    -------
    src, src_mask : Tensor or None
        The source volume and mask on the reordered grid.
    src_affine : numpy.ndarray
        Affine of the reordered grid.
    initial_v2v : numpy.ndarray or None
        The initial transform from the reordered grid.
    reorder : numpy.ndarray
        Reordered to original source voxel transform (identity when nothing moved).
    """
    v2v = initial_v2v if initial_v2v is not None else np.linalg.inv(trg_affine) @ src_affine
    axes = source_axis_order(v2v)
    if axes == [1, 2, 3]:
        return src, src_mask, src_affine, initial_v2v, np.eye(4)

    new_axis = [abs(a) - 1 for a in axes]
    order = [0, 0, 0]
    for old, new in enumerate(new_axis):
        order[new] = old
    flips = [new for new, a in zip(new_axis, axes, strict=True) if a < 0]
    old_shape = [int(v) for v in src.shape[:3]]
    reorder = np.zeros((4, 4), dtype=np.float64)
    reorder[3, 3] = 1.0
    for old, (new, a) in enumerate(zip(new_axis, axes, strict=True)):
        reorder[old, new] = 1.0 if a > 0 else -1.0
        if a < 0:
            reorder[old, 3] = old_shape[old] - 1

    def apply(volume: Tensor) -> Tensor:
        out = volume.permute(*order)
        return (out.flip(flips) if flips else out).contiguous()

    logger.info("Reordering source axes to fit the target: %s", axes)
    return (
        apply(src),
        apply(src_mask) if src_mask is not None else None,
        src_affine @ reorder,
        initial_v2v @ reorder if initial_v2v is not None else None,
        reorder,
    )


def _mask_on_grid(mask: Tensor, mask_affine: np.ndarray | None, affine: np.ndarray, shape: Any) -> Tensor:
    """Return a binary mask on an image grid, resampling it there when it has its own grid."""
    mask = (mask > 0).float()
    same_grid = tuple(mask.shape[:3]) == tuple(shape[:3]) and (
        mask_affine is None or np.allclose(mask_affine, affine, atol=1e-5)
    )
    if same_grid:
        return mask
    mapped = map_r2r(
        mask,
        torch.eye(4),
        source_affine=torch.as_tensor(mask_affine if mask_affine is not None else affine, dtype=torch.float32),
        target_affine=torch.as_tensor(affine, dtype=torch.float32),
        target_shape=tuple(int(v) for v in shape[:3]),
        mode="nearest",
    )
    return (mapped > 0.5).float()


def prepare_pair(
    src: Tensor,
    trg: Tensor,
    src_affine: Tensor | np.ndarray,
    trg_affine: Tensor | np.ndarray,
    *,
    src_mask: Tensor | None = None,
    trg_mask: Tensor | None = None,
    src_mask_affine: Tensor | np.ndarray | None = None,
    trg_mask_affine: Tensor | np.ndarray | None = None,
    initial_v2v: Tensor | np.ndarray | None = None,
    isotropic: bool = True,
    isotropic_size: float | None = None,
    symmetric: bool = True,
) -> PreparedPair:
    """Prepare an image pair for a voxel-space registration pyramid.

    Parameters
    ----------
    src, trg : Tensor
        Source and target volumes.
    src_affine, trg_affine : Tensor or numpy.ndarray
        Their voxel-to-RAS affines.
    src_mask, trg_mask : Tensor or None, optional
        Binary masks; on the image grids unless a mask affine is given.
    src_mask_affine, trg_mask_affine : Tensor or numpy.ndarray or None, optional
        Mask affines when a mask has a grid of its own.
    initial_v2v : Tensor or numpy.ndarray or None, optional
        Initial source to target voxel transform between the original grids.
        It also decides how the source axes are reordered, as in FreeSurfer.
    isotropic : bool, default=True
        Resample both images to an isotropic grid.
    isotropic_size : float or None, optional
        Isotropic voxel size; by default the larger of the two images' smallest
        voxel sides, as FreeSurfer chooses it.
    symmetric : bool, default=True
        Give both isotropic grids the larger size per axis.

    Returns
    -------
    PreparedPair
        The prepared volumes, masks, affines, initial transform and the
        transforms back to the original grids.
    """

    def as_np(matrix: Tensor | np.ndarray | None) -> np.ndarray | None:
        if matrix is None:
            return None
        if isinstance(matrix, Tensor):
            matrix = matrix.detach().cpu().double().numpy()
        return np.asarray(matrix, dtype=np.float64)

    src_aff = as_np(src_affine)
    trg_aff = as_np(trg_affine)
    init = as_np(initial_v2v)
    src_mask = _mask_on_grid(src_mask, as_np(src_mask_affine), src_aff, src.shape) if src_mask is not None else None
    trg_mask = _mask_on_grid(trg_mask, as_np(trg_mask_affine), trg_aff, trg.shape) if trg_mask is not None else None

    src, src_mask, src_aff, init, reorder = reorient_source(src, src_mask, src_aff, trg_aff, init)
    src_to = reorder
    trg_to = np.eye(4)
    isosize = None
    if isotropic:
        src_zooms = np.linalg.norm(src_aff[:3, :3], axis=0)
        trg_zooms = np.linalg.norm(trg_aff[:3, :3], axis=0)
        isosize = float(isotropic_size) if isotropic_size is not None else float(max(src_zooms.min(), trg_zooms.min()))
        src_shape = isotropic_shape(src.shape, src_aff, isosize)
        trg_shape = isotropic_shape(trg.shape, trg_aff, isosize)
        if symmetric:
            src_shape = trg_shape = tuple(max(s, t) for s, t in zip(src_shape, trg_shape, strict=True))
        src_iso, src_iso_aff, rsrc = resample_isotropic_padded(src, src_aff, isosize, src_shape)
        trg_iso, trg_iso_aff, rtrg = resample_isotropic_padded(trg, trg_aff, isosize, trg_shape)
        rsrc_np = rsrc.double().numpy()
        rtrg_np = rtrg.double().numpy()
        if src_mask is not None:
            src_mask = resample_isotropic_tensor(src_mask, src_aff, isosize, out_shape=src_shape, mode="nearest")[0]
            src_mask = (src_mask > 0.5).float()
        if trg_mask is not None:
            trg_mask = resample_isotropic_tensor(trg_mask, trg_aff, isosize, out_shape=trg_shape, mode="nearest")[0]
            trg_mask = (trg_mask > 0.5).float()
        if init is not None:
            init = np.linalg.inv(rtrg_np) @ init @ rsrc_np
        src, trg = src_iso, trg_iso
        src_aff, trg_aff = src_iso_aff.double().numpy(), trg_iso_aff.double().numpy()
        src_to = src_to @ rsrc_np
        trg_to = trg_to @ rtrg_np

    return PreparedPair(
        src=src,
        trg=trg,
        src_mask=src_mask,
        trg_mask=trg_mask,
        src_affine=torch.from_numpy(np.asarray(src_aff, dtype=np.float64)),
        trg_affine=torch.from_numpy(np.asarray(trg_aff, dtype=np.float64)),
        src_to_original=torch.from_numpy(np.asarray(src_to, dtype=np.float64)),
        trg_to_original=torch.from_numpy(np.asarray(trg_to, dtype=np.float64)),
        initial_v2v=torch.from_numpy(init) if init is not None else None,
        isosize=isosize,
    )


__all__ = [
    "PreparedPair",
    "isotropic_shape",
    "prepare_pair",
    "reorient_source",
    "resample_isotropic_padded",
    "source_axis_order",
]
