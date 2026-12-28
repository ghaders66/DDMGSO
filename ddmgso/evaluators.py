"""Evaluation layer shared by all methods: budget accounting, cache and run log.

A solver evaluates a list of meshes in one call (one Slide3 computation holds
several user-defined surfaces). Every method - D-DMGSO, the LR4 refinement and PSO -
goes through the same CountingObjective, so budgets, cache rules and geometric
rejections are identical for all of them.

Accounting rules
----------------
* charged evaluation = one surface sent to the solver;
* geometric rejection by the family (screening) = free, returns +inf;
* exact duplicate mesh (content hash) = free cache hit;
* solver rejection (Slide3 error code) = one charged evaluation, returns +inf;
* proposal_limit caps the total number of proposed points.

Every proposal is written to a JSON-lines log; an interrupted run is resumed by
replaying the recorded solver results (the methods are deterministic, so the
same proposals are made again).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .meshio import mesh_digest
from .screening import SurfaceRejected


class BudgetExhausted(BaseException):
    """Raised through the optimizer when the solver-call budget is used up."""


class ProposalLimit(BaseException):
    """Raised when too many points were proposed (e.g. all infeasible)."""


class SolverUnavailable(BaseException):
    """Infrastructure failure (licence lost, engine missing or interrupted). A
    BaseException, so that the optimizer stops instead of turning it into FS = inf.
    Completed evaluations stay in the log for resume."""


Mesh = Tuple[np.ndarray, np.ndarray]


@dataclass
class EvalRecord:
    call: int            # solver-call index (1-based); 0 for free events
    kind: str            # 'solver' | 'solver_rejected' | 'geometry_rejected' | 'cache'
    u: List[float]
    fs: Optional[float]
    digest: Optional[str]
    batch: int


class CountingObjective:
    def __init__(self, family, solver, budget: int, proposal_limit: Optional[int] = None,
                 log_path: Optional[Path] = None, resume: bool = False):
        self.family = family
        self.solver = solver
        self.budget = int(budget)
        self.proposal_limit = proposal_limit or 200 * self.budget
        self.calls = 0
        self.proposals = 0
        self.batches = 0
        self.cache: Dict[str, float] = {}
        self.records: List[EvalRecord] = []
        self.best_fs = np.inf
        self.best_u: Optional[np.ndarray] = None
        self.curve: List[float] = []          # best-so-far after each solver call
        self.log_path = Path(log_path) if log_path else None
        self.t0 = time.time()
        # Resume: solver results of an interrupted run, keyed by mesh digest.
        # Methods are deterministic, so re-running them replays the same
        # proposals; recorded results are served without calling the solver
        # and are counted exactly as before.
        self.replay: Dict[str, Optional[float]] = {}
        self.n_replayed = 0
        if self.log_path and self.log_path.exists():
            if resume:
                for line in self.log_path.read_text(encoding='utf-8').splitlines():
                    r = json.loads(line)
                    if r['kind'] in ('solver', 'solver_rejected'):
                        self.replay[r['digest']] = r['fs']
                self.log_path.replace(self.log_path.with_suffix('.interrupted.jsonl'))
            else:
                self.log_path.unlink()

    # -- helpers
    def _log(self, rec: EvalRecord) -> None:
        self.records.append(rec)
        if self.log_path:
            with self.log_path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps(rec.__dict__) + '\n')

    @property
    def exhausted(self) -> bool:
        return self.calls >= self.budget

    def batch(self, U: np.ndarray) -> np.ndarray:
        U = np.atleast_2d(np.asarray(U, dtype=float))
        vals = np.full(U.shape[0], np.inf)
        pending: List[Tuple[int, str, Mesh]] = []
        first_of: Dict[str, int] = {}
        dups: List[Tuple[int, str]] = []
        for i, u in enumerate(U):
            self.proposals += 1
            if self.proposals > self.proposal_limit:
                raise ProposalLimit(f'{self.proposals} proposals')
            try:
                V, F = self.family.generate(np.clip(u, 0.0, 1.0))
            except SurfaceRejected:
                self._log(EvalRecord(0, 'geometry_rejected', u.tolist(), None, None, self.batches))
                continue
            d = mesh_digest(V, F)
            if d in self.cache:
                vals[i] = self.cache[d]
                self._log(EvalRecord(0, 'cache', u.tolist(), None if not np.isfinite(vals[i]) else float(vals[i]), d, self.batches))
                continue
            if d in first_of:                       # duplicate inside this batch
                dups.append((i, d))
                continue
            first_of[d] = i
            pending.append((i, d, (V, F)))
        if pending:
            room = self.budget - self.calls
            if room <= 0:
                raise BudgetExhausted()
            todo = pending[:room]
            fresh = [t for t in todo if t[1] not in self.replay]
            got: Dict[str, Optional[float]] = {}
            self.batches += 1                         # replayed batches were real batches
            if fresh:
                try:
                    res = self.solver.evaluate_batch([m for _, _, m in fresh])
                except Exception as exc:          # never becomes FS = inf
                    raise SolverUnavailable(f'{type(exc).__name__}: {exc}') from exc
                if len(res) != len(fresh):
                    raise SolverUnavailable('solver returned a wrong number of results')
                got = {d: v for (_, d, _), v in zip(fresh, res)}
            fs = []
            for _, d, _ in todo:
                if d in got:
                    fs.append(got[d])
                else:
                    fs.append(self.replay[d])
                    self.n_replayed += 1
            for (i, d, _), v in zip(todo, fs):
                self.calls += 1
                value = np.inf if v is None else float(v)
                self.cache[d] = value
                vals[i] = value
                if value < self.best_fs:
                    self.best_fs, self.best_u = value, U[i].copy()
                self.curve.append(self.best_fs)
                self._log(EvalRecord(self.calls, 'solver' if v is not None else 'solver_rejected',
                                     U[i].tolist(), v, d, self.batches))
            # duplicates inside the batch take the value of their first copy
            for i, d in dups:
                if d in self.cache:
                    vals[i] = self.cache[d]
                    self._log(EvalRecord(0, 'cache', U[i].tolist(), None, d, self.batches))
            if len(pending) > room:
                raise BudgetExhausted()
        return vals

    def scalar(self, u: np.ndarray) -> float:
        return float(self.batch(np.asarray(u)[None, :])[0])

    def summary(self) -> Dict:
        kinds: Dict[str, int] = {}
        for r in self.records:
            kinds[r.kind] = kinds.get(r.kind, 0) + 1
        return {'best_fs': None if not np.isfinite(self.best_fs) else float(self.best_fs),
                'best_u': None if self.best_u is None else self.best_u.tolist(),
                'solver_calls': self.calls, 'batches': self.batches, 'proposals': self.proposals,
                'events': kinds, 'replayed_calls': self.n_replayed, 'curve': [None if not np.isfinite(c) else float(c) for c in self.curve],
                'wall_s': time.time() - self.t0}
