"""
web.py -- thin glue between the solver and the browser (called from worker.js through Pyodide).

The solver itself knows nothing about the web; this module only converts JSON in -> simulate() -> JSON out,
and hands the big frame array over separately as a float32 buffer (much faster than JSON for ~1.6 million numbers).
"""
import json

import numpy as np

from .parameters import NFRAMES
from .driver import simulate

_last_frames = None


def _clean(a):
    """JSON cannot hold NaN: turn non-finite numbers into null."""
    return [None if not np.isfinite(v) else float(v) for v in a]


def run_for_web(params_json, progress=None):
    """Run from a JSON string of parameters; return JSON metadata. Fetch the frames afterwards with get_frames()."""
    global _last_frames
    res = simulate(json.loads(params_json), progress)
    _last_frames = np.ascontiguousarray(res.pop('frames'), dtype=np.float32)
    meta = {k: (_clean(v) if isinstance(v, np.ndarray) else v) for k, v in res.items()}
    meta.update(x=res['x'].tolist(), z=res['z'].tolist(), nx=len(res['x']), nz=len(res['z']), nframes=NFRAMES)
    return json.dumps(meta)


def get_frames():
    return _last_frames
