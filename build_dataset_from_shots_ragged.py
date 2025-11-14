import numpy as np
import dask
import dask.array as da
import xarray as xr

from typing import Sequence, Dict


def build_dataset_from_shots_ragged(
    bucket: str,
    shots: Sequence[int],
    signals: Sequence[str],
    cache_root: str = "/scratch/shots_cache",
) -> xr.Dataset:
    """
    Build an xarray Dataset with ragged time + data per signal and shot.

    For each signal `sig`, we create two DataArrays:
        - f"{sig}_time": dims ("shot",), dtype=object
        - sig:          dims ("shot",), dtype=object

    Each element of those arrays is a 1D NumPy array with its own length.
    """
    delayed_per_shot = build_per_shot_delayed_dicts(
        bucket=bucket,
        shots=shots,
        signals=signals,
        cache_root=cache_root,
    )

    coords = {"shot": ("shot", list(shots))}
    data_vars: Dict[str, xr.DataArray] = {}

    # For each signal, construct ragged time + data arrays
    for sig in signals:
        # Delayed objects that pick 'time' and 'data' for this signal from the per-shot dicts
        delayed_times = [
            dask.delayed(lambda d, s=sig: d[s]["time"])(d_dict)
            for d_dict in delayed_per_shot
        ]
        delayed_data = [
            dask.delayed(lambda d, s=sig: d[s]["data"])(d_dict)
            for d_dict in delayed_per_shot
        ]

        # Wrap each delayed into a scalar dask.array (shape=(), dtype=object)
        time_scalars = [
            da.from_delayed(dt, shape=(), dtype=object) for dt in delayed_times
        ]
        data_scalars = [
            da.from_delayed(dd, shape=(), dtype=object) for dd in delayed_data
        ]

        # Stack along shot dimension → (n_shots,) object array
        time_da = da.stack(time_scalars, axis=0)
        data_da = da.stack(data_scalars, axis=0)

        # Define xarray DataArrays with dims ("shot",)
        data_vars[f"{sig}_time"] = xr.DataArray(
            time_da, dims=("shot",), coords={"shot": coords["shot"]}, name=f"{sig}_time"
        )
        data_vars[sig] = xr.DataArray(
            data_da, dims=("shot",), coords={"shot": coords["shot"]}, name=sig
        )

    ds = xr.Dataset(data_vars=data_vars, coords=coords)
    return ds