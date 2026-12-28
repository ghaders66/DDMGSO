"""Run one method with one run identifier on one family and one solver under the common accounting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from .evaluators import BudgetExhausted, CountingObjective, ProposalLimit
from .methods import METHODS


def run_one(method: str, family, solver, budget: int, seed: int,
            log_dir: Optional[Path] = None, proposal_limit: Optional[int] = None,
            resume: bool = False) -> Dict:
    log = None
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log = log_dir / f'{method}_seed{seed:03d}.jsonl'
    obj = CountingObjective(family, solver, budget, proposal_limit, log, resume=resume)
    stop = 'running'
    try:
        METHODS[method](obj, family.dim, seed)
        stop = 'method_returned'
    except BudgetExhausted:
        stop = 'budget'
    except ProposalLimit:
        stop = 'proposal_limit'
    out = {'method': method, 'seed': seed, 'budget': budget, 'family': family.name,
           'solver': getattr(solver, 'name', type(solver).__name__), 'stop': stop, **obj.summary()}
    if log_dir is not None:
        (log_dir / f'{method}_seed{seed:03d}.summary.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    return out
