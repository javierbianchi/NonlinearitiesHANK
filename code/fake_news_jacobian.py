# Assembles the full Jacobian from the fake-news vectors and forecasts. (Auclert, Bardoczy, Rognlie, Straub, ECMA 2021: "Using the Sequence-Space Jacobian to Solve and Estimate Heterogeneous-Agent Models")
from __future__ import annotations
import time
import numpy as np
INPUTS=('r','transfer','labor_scale','eps_beta')
OUTPUTS=('C','A','lambda')

def steady_forecasts(hh,T):
    started=time.perf_counter();m=hh.m
    reports,lots,massgap=hh.steady_operators()
    initial={'C':reports['c'],'lambda':reports['lambda'],
             'A':np.array([[lots[b,z].T@m.a/m.support_mass for z in range(m.nz)] for b in range(m.nb)])}
    E={}
    for out,first in initial.items():
        v=first.copy();array=np.empty((max(T-1,0),np.prod(hh.shape)))
        for t in range(T-1):
            array[t]=v.ravel()
            expected=hh.expected(v)
            v=np.array([[lots[b,z].T@expected[b,z]/m.support_mass for z in range(m.nz)] for b in range(m.nb)])*hh.survival
            if hh.delta:v+=hh.delta*float(np.sum(hh.birth*expected))
        E[out]=array
    return E,{'seconds':time.perf_counter()-started,'maximum_steady_lottery_mass_gap':float(massgap)}


def assemble(hh,raw,E,T):
    started=time.perf_counter();answer={out:{} for out in OUTPUTS}
    for name in INPUTS:
        d=raw['dist'][name]
        assert d.shape==(np.prod(hh.shape),T)
        for out in OUTPUTS:
            F=np.empty((T,T));F[0]=raw['news'][out][name]
            if T>1:F[1:]=E[out]@d
            J=F.copy()
            for t in range(1,T):J[t,1:]+=J[t-1,:-1]
            answer[out][name]=J
    return answer,time.perf_counter()-started
