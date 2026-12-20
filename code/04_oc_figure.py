"""Draw Figure 1: O-C diagram of WASP-36 b.  Run from the repository root after 03_ephemeris_analysis.py."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False})
D = pd.read_csv('data/w36_all_epochs.csv')
E = D.E.values.astype(float); t = D.tc.values; s = D.err.values; w = 1 / s**2
X1 = np.c_[np.ones_like(E), E]; X2 = np.c_[X1, E**2]
C1 = np.linalg.inv(X1.T @ (X1 * w[:, None])); q1 = C1 @ (X1.T @ (w * t)); oc = (t - X1 @ q1) * 1440
C2 = np.linalg.inv(X2.T @ (X2 * w[:, None])); q2 = C2 @ (X2.T @ (w * t))
Eg = np.linspace(E.min() - 50, E.max() + 50, 400); Xg2 = np.c_[np.ones_like(Eg), Eg, Eg**2]; Xg1 = Xg2[:, :2]
quad = (Xg2 @ q2 - Xg1 @ q1) * 1440; sq = np.sqrt(np.einsum('ij,jk,ik->i', Xg2, C2, Xg2)) * 1440

fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.axhline(0, color='0.6', lw=0.8)
ax.fill_between(Eg, quad - sq, quad + sq, color='#d9a441', alpha=0.25, lw=0)
ax.plot(Eg, quad, color='#b5791a', lw=1.2, label='Changing-period fit (±1σ)')
m = (D.src == 'literature').values
ax.errorbar(E[m], oc[m], s[m] * 1440, fmt='s', ms=4, mfc='white', mec='0.2', ecolor='0.5', elinewidth=0.8,
            capsize=0, label='Published ground-based, 2010–2017 (n = %d)' % m.sum())
ax.errorbar(E[~m], oc[~m], s[~m] * 1440, fmt='o', ms=3, color='#2b6cb0', ecolor='#9cc0e6', elinewidth=0.8,
            capsize=0, label='TESS, this work, 2019–2026 (n = %d)' % (~m).sum())
ax.set_xlabel('Epoch (orbits from 2019 Feb 13)'); ax.set_ylabel('O − C (min)')
ax.set_title('WASP-36 b transit times follow a constant period', loc='left', pad=26)
ax.set_ylim(-7, 7); ax.margins(x=0.02); ax.legend(loc='upper left', frameon=False)
sec = ax.secondary_xaxis('top', functions=(lambda e: 2019.12 + e * 1.5373655 / 365.25,
                                           lambda y: (y - 2019.12) * 365.25 / 1.5373655))
sec.set_xlabel('Year', labelpad=7)
fig.savefig('figures/w36_oc.png', dpi=400, bbox_inches='tight')
