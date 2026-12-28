"""Compute input text of a Slide3 model with N user-defined general surfaces.

The text keeps every byte of the source outside the 'general surfaces:' block and
the surface vertices; cell vertices keep their identifiers. job.py writes the text
into a copy of the model file.
"""
from __future__ import annotations

import re
from typing import List, Sequence, Tuple

import numpy as np

_TRI = re.compile(r'vertices:\s*\[(\d+),(\d+),(\d+)\]')


def _nl(text: str) -> str:
    return '\r\n' if '\r\n' in text[:2000] else '\n'



def user_surface_mode(text: str) -> str:
    """Set the model to evaluate only the given general surfaces: surface_type any,
    search_method none, and no search sections (surface optimization, taper search).
    A model saved with search settings (Case B) is converted; a model already in this
    mode (Case A) is returned unchanged."""
    nl = _nl(text)
    text = re.sub(r'(\n\tsurface_type: )[^\r\n]*', r'\g<1>any', text, count=1)
    text = re.sub(r'(\n\tsearch_method: )[^\r\n]*', r'\g<1>none', text, count=1)
    for sec in ('surface optimization:', 'taper search:'):
        text = re.sub(re.escape(nl) + re.escape(sec) + r'[ \t]*' + re.escape(nl) + r'(?:\t[^\r\n]*' + re.escape(nl) + r')*',
                      nl, text, count=1)
    if 'general surfaces:' not in text:                 # no user surfaces yet: empty section before 'vertices:'
        m = re.search(r'(^|\r?\n)vertices:[ \t]*\r?\n', text)
        at = m.start() + len(m.group(1))
        text = text[:at] + 'general surfaces:' + nl + nl + nl + text[at:]
    return text

def surface_vertex_ids(text: str) -> List[int]:
    start = text.index('general surfaces:')
    # the 'vertices:' section header starts a line
    end = re.search(r'(\r?\n)vertices:', text[start:]).start() + start
    ids = sorted({int(i) for t in _TRI.findall(text[start:end]) for i in t})
    return ids


def with_surfaces(text: str, meshes: Sequence[Tuple[np.ndarray, np.ndarray]], uids: Sequence[str]) -> str:
    if len(meshes) != len(uids) or not meshes:
        raise ValueError('need one uid per mesh')
    text = user_surface_mode(text)
    nl = _nl(text)
    gs = text.index('general surfaces:')
    vm = re.search(r'(\r?\n)vertices:\s*\r?\n', text[gs:])
    vs = gs + vm.start() + len(vm.group(1))            # start of 'vertices:' line
    cm = re.search(r'(\r?\n)cells:', text[vs:])
    ce = vs + cm.start() + len(cm.group(1))            # start of 'cells:' line
    old_ids = set(surface_vertex_ids(text))
    vlines = text[vs:ce].split(nl)
    header, body = vlines[0], [l for l in vlines[1:] if l.strip()]
    keep = []
    max_id = 0
    for l in body:
        k = int(l.split()[0])
        if k not in old_ids:
            keep.append(l)
            max_id = max(max_id, k)
    new_v, blocks = [], []
    nid = max_id
    for s, ((V, F), uid) in enumerate(zip(meshes, uids), start=1):
        base = nid + 1
        for p in V:
            nid += 1
            new_v.append(f'\t{nid}\t x: {p[0]:.15g}\t y: {p[1]:.15g}\t z: {p[2]:.15g}')
        tri = [f'\t\t\t\t{k}  vertices: [{a + base},{b + base},{c + base}]' for k, (a, b, c) in enumerate(F, start=1)]
        blocks.append(nl.join([f'\t\tgeneralsurface: {s}', f'\t\tid: {uid}', f'\t\t\tnumtriangles: {len(F)}'] + tri))
    gs_block = 'general surfaces:' + nl + nl.join(blocks) + nl + nl + nl
    v_block = nl.join([header] + keep + new_v) + nl + nl
    return text[:gs] + gs_block + v_block + text[ce:]
