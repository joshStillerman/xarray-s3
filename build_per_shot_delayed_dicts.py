import dask
from typing import Sequence


def build_per_shot_delayed_dicts(
    bucket: str,
    shots: Sequence[int],
    signals: Sequence[str],
    cache_root: str = "/scratch/shots_cache",
):
    """
    Returns a list of delayed objects, one per shot.

    Each delayed object, when computed, yields:
        {signal: {"time": np.ndarray, "data": np.ndarray}}
    """
    delayed_per_shot = [
        dask.delayed(load_all_signals_from_shot)(
            bucket, shot_id, signals, cache_root
        )
        for shot_id in shots
    ]
    return delayed_per_shot