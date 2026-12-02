# -*- coding: utf-8 -*-
"""Figura 1: Serie cruda, ajuste lineal (OLS) por dominio y sobre corpus total (2019–2026*)."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 9,
    'axes.linewidth': 0.6, 'axes.edgecolor': '#444444',
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.color': '#444444', 'ytick.color': '#444444',
    'axes.labelcolor': '#222222', 'text.color': '#222222',
})

NEGRO, GRIS_MEDIO, GRIS_CLARO = '#1a1a1a', '#5a5a5a', '#969696'


def prep(f, cl, dominio_id):
    d = pd.read_csv(f, low_memory=False)
    d['dt'] = pd.to_datetime(d.date_dt, utc=True, errors='coerce')
    d['logtok'] = np.log((d.num_tokens).clip(lower=1))
    d = d.dropna(subset=['dt', 'ppl', 'username', 'logtok', cl])
    d = d[d.dt.dt.year.between(2019, 2026)].reset_index(drop=True)
    d['anio'] = d.dt.dt.year.astype(int)
    d['dominio'] = dominio_id
    return d


def trazar_con_parcial(ax, anios, vals, ls, marker, color, mfc_main, ms, label, zorder):
    anios = np.asarray(anios)
    vals = np.asarray(vals)
    if 2026 in anios and len(anios) >= 2:
        ax.plot(anios[:-1], vals[:-1], linestyle=ls, marker=marker, color=color,
                mfc=mfc_main, mec=color, mew=1.05, lw=1.55, ms=ms, label=label, zorder=zorder)
        ax.plot(anios[-2:], vals[-2:], linestyle=':', color=color, lw=1.35, zorder=zorder - 0.5)
        ax.plot([anios[-1]], [vals[-1]], linestyle='none', marker=marker, color=color,
                mfc='white', mec=color, mew=1.1, ms=ms + 0.15, zorder=zorder + 0.5)
    else:
        ax.plot(anios, vals, linestyle=ls, marker=marker, color=color,
                mfc=mfc_main, mec=color, mew=1.05, lw=1.55, ms=ms, label=label, zorder=zorder)


A = prep("./trabajo python/tweets_python_def.csv", 'cluster', 'tecnico')
B = prep("./trabajo teletrabajo/tweets_teletrabajo_def.csv", 'cluster', 'simbolico')

DOM = [
    ('Dominio simbólico-organizativo', 'simbolico', B),
    ('Dominio técnico', 'tecnico', A),
]

df_total = pd.concat([A, B], ignore_index=True)
logtok_total_mean = df_total['logtok'].mean()
m_ols_total = smf.ols('ppl ~ logtok + C(anio) * C(dominio)', data=df_total).fit()

fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.65), sharey=True, dpi=300)

for ax, (nom, dom_id, d) in zip(axes, DOM):
    aa = sorted(a for a in d.anio.unique() if (d.anio == a).sum() >= 100)
    d_aa = d[d.anio.isin(aa)]

    if 2026 in aa:
        ax.axvspan(2025.55, 2026.45, color='#f3f3f3', zorder=0)

    crudo = d_aa.groupby('anio').ppl.mean().reindex(aa)

    m_ind = smf.ols('ppl ~ logtok + C(anio)', data=d_aa).fit()
    ajust_ind = pd.Series(
        m_ind.predict(pd.DataFrame({'anio': aa, 'logtok': d_aa['logtok'].mean()})).values,
        index=aa
    )

    ajust_tot = pd.Series(
        m_ols_total.predict(pd.DataFrame({'anio': aa, 'dominio': dom_id, 'logtok': logtok_total_mean})).values,
        index=aa
    )

    trazar_con_parcial(ax, aa, crudo.values, '-', 'o', NEGRO, NEGRO, 4.3, 'Serie cruda', 4)
    trazar_con_parcial(ax, aa, ajust_ind.values, '--', 's', GRIS_MEDIO, 'white', 4.2,
                       'Ajustada por longitud (dominio)', 3)
    trazar_con_parcial(ax, aa, ajust_tot.values, '-.', '^', GRIS_CLARO, 'white', 4.5,
                       'Ajustada por longitud (corpus total)', 2)

    ax.axvline(2022.9, color='#bbbbbb', lw=0.8, ls=':', zorder=1)
    ax.set_title(nom, fontsize=10.0, pad=8)
    ax.set_xticks(aa)
    ax.set_xticklabels([f"{a}*" if a == 2026 else str(a) for a in aa], rotation=45, fontsize=8.0)
    ax.grid(axis='y', color='#e8e8e8', lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

axes[0].set_ylabel('Perplexity media', fontsize=9.0)
axes[0].legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#e0e0e0', fontsize=7.4)

fig.tight_layout(rect=[0, 0.08, 1, 1], w_pad=1.5)
fig.text(
    0.52, 0.015,
    'La línea vertical punteada marca diciembre de 2022. Ajustes estimados mediante regresión lineal (OLS):\n'
    'por dominio (longitud media propia) y sobre el corpus total unido (longitud media conjunta). * 2026 corresponde a un año parcial.',
    ha='center', va='center', fontsize=7.2, color='#555555', style='italic', linespacing=1.35
)
fig.savefig('figura1_ols_2026.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('✅ figura1_ols_2026.png lista')