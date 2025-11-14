import shutil
from pathlib import Path
from typing import Sequence, Dict, Any

import numpy as np
from MDSplus import Tree
from shotstore import download_shot  # from our earlier package


def load_all_signals_from_shot(
    bucket: str,
    shot_id: int,
    signals: Sequence[str],
    cache_root: str = "/scratch/shots_cache",
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Download one shot archive from S3, read ALL requested signals and their
    time coordinates (dim_of), then clean up.

    Returns
    -------
    dict:
        {
          signal_name: {
            "time": np.ndarray,   # dim_of(signal)
            "data": np.ndarray,   # signal values
          },
          ...
        }
    """
    # 1) Download + extract this shot
    shot_dir = download_shot(
        bucket=bucket,
        shot_id=shot_id,
        dest_root=cache_root,
        skip_if_present=False,
        overwrite=True,
    )

    result: Dict[str, Dict[str, np.ndarray]] = {}

    try:
        # 2) Open your local MDSplus tree for this shot.
        #    You’ll adapt this to your actual on-disk layout / env vars.
        with Tree("mytree", shot_id, "READONLY") as tree:
            for sig in signals:
                node = tree.getNode(sig)

                # Data
                data = np.asarray(node.data())

                # Time: there are a few ways; here's an explicit dim_of():
                # _sig is the node; dim_of(_sig) returns the dimension object.
                dim = node.getDimensionAt(0).data()  # or tree.get("dim_of(_sig)") etc.
                time = np.asarray(dim)

                result[sig] = {"time": time, "data": data}
    finally:
        # 3) Delete local cache for this shot
        shutil.rmtree(shot_dir, ignore_errors=True)

    return result