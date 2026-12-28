"""Problem definitions of the two case studies.

The case is selected with the environment variable DDMGSO_CASE:

  ex4      Case A, isotropic open pit (Rocscience Example 4). The study region is the
           plan box of the end-point coordinates Ax, Ay, Bx, By; the whole-pit runs use
           the extent of the model (30 m inside its edges).
  model1s  Case B, structurally controlled open pit of Salvalaggio et al. (2026). The
           search region is the largest sliding-prone zone of the kinematic screening of
           the joint data of the model (scripts/kinematic_screening.py) plus 150 m.

The Slide3 model files are not part of the repository. Each case folder below
``model_data/`` must contain the model file and the column index derived from it
(scripts/build_column_index.py); see README.md.
"""
from __future__ import annotations

import os
from pathlib import Path

from .families import Nurbs11
from .model import ColumnIndex

_ALIASES = {'case_a': 'ex4', 'case_b': 'model1s'}
MODEL = _ALIASES.get(os.environ.get('DDMGSO_CASE', 'ex4'), os.environ.get('DDMGSO_CASE', 'ex4'))
ROOT = Path(__file__).resolve().parent.parent
_CFG = {
    # ground grid of the model: x -2150..1585, y -2010..2020; minimum-depth filter 50 m
    'ex4': dict(folder='case_a', tag='',
                roi_x=(-2150.0, -1350.0), roi_y=(-950.0, -150.0), z=(1680.0, 2450.0),
                full_x=(-2150.0, 1585.0), full_y=(-2010.0, 2020.0), min_depth=50.0),
    # ground grid 614212.5..616697.5 x 5845792.5..5848077.5 (h = 5 m); minimum-depth filter 5 m
    'model1s': dict(folder='case_b', tag='_m1s',
                    roi_x=(615262.5, 616562.5), roi_y=(5846282.5, 5847182.5), z=(450.0, 890.0),
                    full_x=(614242.5, 616667.5), full_y=(5845822.5, 5848047.5), min_depth=5.0),
}
if MODEL not in _CFG:
    raise ValueError(f'DDMGSO_CASE={MODEL!r}: use one of {sorted(_CFG) + sorted(_ALIASES)}')
_C = _CFG[MODEL]
DATA = Path(os.environ.get('DDMGSO_MODEL_DATA', ROOT / 'model_data')) / _C['folder']
SOURCE = DATA / 'model.slide3m2'          # the Slide3 model (not distributed)
MODEL_TAG = _C['tag']                     # appended to result-folder names
MIN_DEPTH = _C['min_depth']               # minimum-depth filter of the model (m)

ROI_X = _C['roi_x']
ROI_Y = _C['roi_y']
Z_RANGE = _C['z']                         # ground elevation range (bounds of the floor level gamma)
FULL_X = _C['full_x']
FULL_Y = _C['full_y']


def load_index() -> ColumnIndex:
    return ColumnIndex.load(DATA / 'column_index_h5.npz')


def nurbs11(index: ColumnIndex) -> Nurbs11:
    """Eleven-parameter NURBS family on the search region of the case."""
    lo = [ROI_X[0], ROI_Y[0], ROI_X[0], ROI_Y[0], 50.0, 0.0, 0.1, 0.1, 0.1, 0.1, Z_RANGE[0]]
    hi = [ROI_X[1], ROI_Y[1], ROI_X[1], ROI_Y[1], 600.0, 30.0, 16.0, 16.0, 16.0, 16.0, Z_RANGE[1]]
    return Nurbs11(lo, hi, ground=index.ground_at)


def nurbs11_full(index: ColumnIndex) -> Nurbs11:
    """The same family on the whole model (whole-pit search)."""
    lo = [FULL_X[0], FULL_Y[0], FULL_X[0], FULL_Y[0], 50.0, 0.0, 0.1, 0.1, 0.1, 0.1, Z_RANGE[0]]
    hi = [FULL_X[1], FULL_Y[1], FULL_X[1], FULL_Y[1], 600.0, 30.0, 16.0, 16.0, 16.0, 16.0, Z_RANGE[1]]
    return Nurbs11(lo, hi, ground=index.ground_at)
