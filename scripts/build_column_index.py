"""Build the column index (ground grid and vertical material intervals, h = 5 m) of a case
from its Slide3 model file.

Usage
    set DDMGSO_CASE=ex4   (or model1s)
    python scripts/build_column_index.py

Reads model_data/<case>/model.slide3m2 and writes model_data/<case>/column_index_h5.npz
and model_data/<case>/compute.txt (the compute text of the model).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddmgso import problems as P                                        # noqa: E402
from ddmgso.model import ColumnIndex, ComputeModel, read_compute_blob   # noqa: E402


def main():
    src = P.DATA / 'compute.txt'
    if not src.exists():
        src.write_bytes(read_compute_blob(P.SOURCE).encode('utf-8'))
    ColumnIndex.build(ComputeModel.from_file(src), h=5.0).save(P.DATA / 'column_index_h5.npz')
    print('written', P.DATA / 'column_index_h5.npz')


if __name__ == '__main__':
    main()
