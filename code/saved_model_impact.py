# Evaluates the impact response of a saved model in parallel, without rebuilding it. Used by the appendix cases.
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import numpy as np
from household_model import NoiseModel
from integration_compiled import CompiledIncomeIntegration

class CompiledSavedImpactEvaluator:
    def __init__(self, case, workers=4):
        self.case = Path(case).resolve()
        self.model = NoiseModel.load(self.case)
        self.model_sha256 = hashlib.sha256((self.case / 'model.npz').read_bytes()).hexdigest()
        self.annual_gdp = self.model.annual_gdp
        self.workers = max(1, int(workers))
        self.states = [(b, z) for b in range(self.model.nb) for z in range(self.model.nz)]
        self.backends = {pair: CompiledIncomeIntegration() for pair in self.states}
        for backend in self.backends.values():
            backend._rule(self.model.mu, self.model.sd, self.model.nodes)
        self.executor = ThreadPoolExecutor(max_workers=self.workers)
        self.level_cache = {}
        self._constrained_share = None

    def _evaluate(self, delta):
        m = self.model
        A = (1 + m.r) * m.a + m.transfer + float(delta)
        def one(pair):
            b, z = pair
            output, _ = self.backends[pair]._run(
                A, m.base[z], m.q, m.x_pts[b, z], m.c_pts[b, z], m.a,
                m.mu, m.sd, nodes=m.nodes, eis=1., context={'model': m},
                mu_report=False, level_report=True, transport=False)
            return float(m.D[b, z] @ output['c']), float(m.D[b, z] @ output['lambda'])
        level, constrained = 0., 0.
        for contribution, mass in self.executor.map(one, self.states):
            level += contribution
            constrained += mass
        if not np.isfinite(level) or not np.isfinite(constrained):
            raise RuntimeError('Nonfinite saved-model impact integration')
        return float(level), float(constrained)

    def level(self, delta_model):
        delta = float(delta_model)
        if not np.isfinite(delta):
            raise ValueError('Finite model-unit transfer required')
        if delta not in self.level_cache:
            value, constrained = self._evaluate(delta)
            self.level_cache[delta] = value
            if delta == 0.:
                self._constrained_share = constrained
        return self.level_cache[delta]

    __call__ = level

    @property
    def constrained_share(self):
        if self._constrained_share is None:
            self.level(0.)
        return self._constrained_share

    def close(self):
        self.executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()
