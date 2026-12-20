"""Combine TESS and ground-based transit times of WASP-36 b and test for a period change.

Run from the repository root:  python code/03_ephemeris_analysis.py
Inputs:  data/tess_times.csv (from 01_tess_timing.py), data/ground_epochs.csv
Output:  data/w36_all_epochs.csv and the numbers quoted in the paper, printed.
"""
import numpy as np, pandas as pd

T = pd.read_csv('data/tess_times.csv', comment='#', header=None,
                names=['ep', 'tc', 'err', 'sector', 'npts', 'rc', 'beta'])
G = pd.read_csv('data/ground_epochs.csv')
P_REF, T_REF = 1.5373655, 2458518.505231          # epoch 0 = first TESS transit (2019 Feb 13)
T['E'] = np.round((T.tc - T_REF) / P_REF).astype(int)
T['src'] = 'TESS'
G['src'] = 'literature'
D = pd.concat([G[['E', 'tc', 'err', 'src']], T[['E', 'tc', 'err', 'src']]], ignore_index=True)
E = D.E.values.astype(float); t = D.tc.values; s = D.err.values; w = 1 / s**2; N = len(t)
lit = (D.src == 'literature').values
YR_MS = 365.25 * 86400 * 1e3


def wfit(X, w=w, t=t):
    C = np.linalg.inv(X.T @ (X * w[:, None])); q = C @ (X.T @ (w * t)); r = t - X @ q
    return q, C, r, np.sum(w * r**2)


X1 = np.c_[np.ones_like(E), E]; X2 = np.c_[X1, E**2]
q1, C1, r1, c1 = wfit(X1); q2, C2, r2, c2 = wfit(X2)
b1 = c1 + 2 * np.log(N); b2 = c2 + 3 * np.log(N)
print('Epochs: %d (ground %d, TESS %d), baseline %.1f yr' % (N, lit.sum(), (~lit).sum(), (t.max() - t.min()) / 365.25))
print('Linear fit: chi2 = %.1f for %d dof (reduced %.2f)' % (c1, N - 2, c1 / (N - 2)))
for name, m in (('ground', lit), ('TESS', ~lit)):
    print('  %s: chi2/n %.2f, O-C rms %.2f min' % (name, np.sum(w[m] * r1[m]**2) / m.sum(), np.std(r1[m]) * 1440))
print('Quadratic fit: chi2 = %.1f; BIC(quadratic) - BIC(linear) = %+.1f' % (c2, b2 - b1))

# leave-one-out
dB = []
for i in range(N):
    k = np.arange(N) != i
    dB.append((wfit(X1[k], w[k], t[k])[3] + 2 * np.log(N - 1)) - (wfit(X2[k], w[k], t[k])[3] + 3 * np.log(N - 1)))
print('Leave-one-out BIC(quadratic) - BIC(linear): %+.1f .. %+.1f' % (-max(dB), -min(dB)))

# period derivative, errors scaled by sqrt(reduced chi2) of the quadratic fit
sc2 = np.sqrt(max(1, c2 / (N - 3)))
dPdE = 2 * q2[2]; e_dPdE = 2 * np.sqrt(C2[2, 2]) * sc2
Pdot = dPdE / q2[1] * YR_MS; e_Pdot = e_dPdE / q2[1] * YR_MS; lim = Pdot - 1.645 * e_Pdot
print('dP/dE = %.2e +- %.2e d/orbit; Pdot = %.1f +- %.1f ms/yr; 95%% one-sided limit Pdot > %.1f ms/yr'
      % (dPdE, e_dPdE, Pdot, e_Pdot, lim))

# tidal quality factor (Goldreich & Soter 1966; Patra et al. 2017), Smith et al. (2012) parameters
Mp, Ms, aR = 2.303 * 9.5459e-4, 1.040, 5.977
Q = 27 * np.pi / 2 * (Mp / Ms) * aR**-5 / (abs(lim) / YR_MS)
print("Q'* > %.1e (95%%)" % Q)
for Qv in (1e5, 1e6):
    print("  Q'* = %.0e -> Pdot = %.2f ms/yr" % (Qv, -27 * np.pi / 2 / Qv * (Mp / Ms) * aR**-5 * YR_MS))

# robustness
w_ = 1 / s**2; C = np.linalg.inv(X1.T @ (X1 * w_[:, None])); r = t - X1 @ (C @ (X1.T @ (w_ * t)))
fl = np.sqrt(np.sum(w_[lit] * r[lit]**2) / lit.sum()); sB = s.copy(); sB[lit] *= fl; wB = 1 / sB**2
c1B = wfit(X1, wB)[3]; q2B, C2B, _, c2B = wfit(X2, wB)
print('Ground errors x%.2f: BIC(quad) - BIC(lin) %+.1f, Pdot %.1f +- %.1f ms/yr' % (
    fl, (c2B + 3 * np.log(N)) - (c1B + 2 * np.log(N)), 2 * q2B[2] / q2B[1] * YR_MS,
    2 * np.sqrt(C2B[2, 2]) * np.sqrt(max(1, c2B / (N - 3))) / q2B[1] * YR_MS))
m = ~lit; qT, CT, _, _ = wfit(X2[m], w[m], t[m])
print('TESS only: Pdot %.1f +- %.1f ms/yr' % (2 * qT[2] / qT[1] * YR_MS, 2 * np.sqrt(CT[2, 2]) / qT[1] * YR_MS))
qO, CO, _, _ = wfit(np.c_[X1, lit.astype(float)])
print('Ground-vs-TESS offset: %.2f +- %.2f min' % (qO[2] * 1440, np.sqrt(CO[2, 2]) * 1440))

# ephemeris at the decorrelated reference epoch, errors scaled by sqrt(reduced chi2) of the linear fit
sc1 = np.sqrt(c1 / (N - 2)); nc = round(-C1[0, 1] / C1[1, 1]); v = np.array([1, nc])
print('Ephemeris: T0 = %.6f +- %.6f BJD_TDB (E = %d), P = %.9f +- %.9f d'
      % (q1[0] + nc * q1[1], np.sqrt(v @ C1 @ v) * sc1, nc, q1[1], np.sqrt(C1[1, 1]) * sc1))

# comparison with ExoClock (Kokori et al. 2023 value as tabulated in ExoClock IV)
EXO_T0, EXO_eT0, EXO_P, EXO_eP = 2456848.926095, 5.6e-5, 1.537365595, 9.4e-8
n = round((EXO_T0 - q1[0]) / q1[1]); v = np.array([1, n])
print('vs ExoClock: period diff %.1f sigma; time at their T0 %.2f +- %.2f min'
      % ((q1[1] - EXO_P) / np.hypot(np.sqrt(C1[1, 1]) * sc1, EXO_eP),
         (EXO_T0 - (q1[0] + n * q1[1])) * 1440, np.hypot(np.sqrt(v @ C1 @ v), EXO_eT0) * 1440))
tt = 2462137.5                                       # 2030 Jan 1
ne = round((tt - q1[0]) / q1[1]); v = np.array([1, ne])
print('Start of 2030 prediction (1 sigma): ours %.2f min, ExoClock %.2f min'
      % (np.sqrt(v @ C1 @ v) * sc1 * 1440, np.hypot(EXO_eT0, (tt - EXO_T0) / EXO_P * EXO_eP) * 1440))

D['oc_lin_min'] = r1 * 1440
D.to_csv('data/w36_all_epochs.csv', index=False)
