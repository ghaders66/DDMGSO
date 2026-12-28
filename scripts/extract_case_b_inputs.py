"""Extract the joint and material data of Case B from the compute text of its Slide3 model.

Usage
    set DDMGSO_CASE=model1s
    python scripts/build_column_index.py        (writes model_data/case_b/compute.txt)
    python scripts/extract_case_b_inputs.py

Writes, next to the compute text,
    aniso_joints.json       joint sets (dip, dip direction, A, B, friction angle) of every
                            generalized anisotropic material (used by the joint prior)
    kinetic_materials.txt   the material lines and the anisotropic strength functions of the
                            compute text (used by the kinetic priors)
"""
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddmgso import problems as P              # noqa: E402
from ddmgso.joints import parse_aniso         # noqa: E402


def main():
    text = (P.DATA / 'compute.txt').read_text(encoding='latin1')
    joints = {m: [asdict(js) for js in sets] for m, sets in parse_aniso(text).items()}
    (P.DATA / 'aniso_joints.json').write_text(json.dumps(joints, indent=1))
    lines = [m.group(0) for m in re.finditer(r'\n\tsoil\d+ = type: [^\n]*', text)]
    i = text.find('anisotropic strength functions:')
    block = text[i:text.find('\n\n', i)] if i >= 0 else ''
    (P.DATA / 'kinetic_materials.txt').write_text(
        '# material lines and anisotropic strength functions of the compute text\n'
        + ''.join(lines) + '\n\n' + block + '\n\n', encoding='latin1')
    print('written aniso_joints.json and kinetic_materials.txt in', P.DATA)


if __name__ == '__main__':
    main()
