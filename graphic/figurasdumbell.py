# -*- coding: utf-8 -*-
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
NEGRO = '#1a1a1a'
GRIS_MEDIA = '#666666'


def prep(f, cl):
    d = pd.read_csv(f, low_memory=False)
    d['dt'] = pd.to_datetime(d.date_dt, utc=True, errors='coerce')
    d['chars'] = d.text_clean.astype(str).str.len()
    d['logtok'] = np.log((d.num_tokens).clip(lower=1))
    d = d.dropna(subset=['dt', 'ppl', 'username', 'logtok', cl])
    # Incluye hasta 2026* (año parcial)
    d = d[d.dt.dt.year.between(2019, 2026)].reset_index(drop=True)
    d['post'] = (d.dt >= pd.Timestamp('2023-01-01', tz='UTC')).astype(int)
    d['pos'] = d[cl].astype(int).astype(str)
    return d


A = prep("./trabajo python/tweets_python_def.csv", 'cluster')
B = prep("./trabajo teletrabajo/tweets_teletrabajo_def.csv", 'cluster')

NOM_B = {'2': 'Gran alcance', '0': 'Veteranos consolidados', '1': 'Curadores pasivos', '3': 'Recientes periféricos'}
NOM_A = {'1': 'Gran alcance', '0': 'Veteranos consolidados', '3': 'Curadores pasivos', '2': 'Recientes periféricos'}

ORDEN_ESTRUCTURAL = [
    'Recientes periféricos',
    'Curadores pasivos',
    'Veteranos consolidados',
    'Gran alcance',
]

DOM = [('Dominio simbólico-organizativo', B, NOM_B), ('Dominio técnico', A, NOM_A)]

fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.65), sharex=True, dpi=300)

for ax, (nom, d, NOM) in zip(axes, DOM):
    d['arquetipo'] = d['pos'].map(NOM)
    L = d['logtok'].mean()

    # 1) Cambio bruto por arquetipo sin controlar longitud (2023–2026* vs. 2019–2022)
    raw = d.groupby(['arquetipo', 'post'])['ppl'].mean().unstack()
    raw_diff = raw[1] - raw[0]

    # 2) Cambio controlado por longitud por arquetipo mediante regresión lineal (OLS)
    m = smf.ols('ppl ~ logtok + C(arquetipo)*C(post)', data=d).fit()
    gg = pd.MultiIndex.from_product([ORDEN_ESTRUCTURAL, [0, 1]], names=['arquetipo', 'post']).to_frame(index=False)
    gg['logtok'] = L
    gg['aj'] = m.predict(gg)
    t = gg.pivot(index='arquetipo', columns='post', values='aj')
    ctrl_diff = t[1] - t[0]

    # 3) Medias globales de la variación en el dominio (manteniendo fija la composición estructural)
    media_raw_dom = d[d['post'] == 1]['ppl'].mean() - d[d['post'] == 0]['ppl'].mean()
    m_global = smf.ols('ppl ~ logtok + post + C(arquetipo)', data=d).fit()
    media_ctrl_dom = m_global.params['post']

    # Porcentaje de tweets largos (>280 chars) en 2023–2026*
    pct = d[d['post'] == 1].groupby('arquetipo')['chars'].apply(lambda x: (x > 280).mean() * 100)

    # Línea de referencia en 0 y medias verticales sutiles al fondo
    ax.axvline(0, color='#bbbbbb', lw=0.8, zorder=0)
    ax.axvline(
        media_raw_dom, color=GRIS_MEDIA, linestyle='--', lw=0.95, alpha=0.45, zorder=1,
        label='Media dominio (sin control)'
    )
    ax.axvline(
        media_ctrl_dom, color=NEGRO, linestyle=':', lw=1.05, alpha=0.45, zorder=1,
        label='Media dominio (con control OLS)'
    )

    y = np.arange(len(ORDEN_ESTRUCTURAL))
    for i, arq in enumerate(ORDEN_ESTRUCTURAL):
        ax.plot([raw_diff[arq], ctrl_diff[arq]], [i, i], color='#c4c4c4', lw=1.55, zorder=2)

    ax.scatter(
        raw_diff[ORDEN_ESTRUCTURAL], y, s=46, facecolor='white', edgecolor=NEGRO,
        lw=1.35, zorder=4, label='Sin control de longitud'
    )
    ax.scatter(
        ctrl_diff[ORDEN_ESTRUCTURAL], y, s=46, color=NEGRO,
        zorder=4, label='Con control de longitud (OLS)'
    )

    etiq = [f"{arq}  ◆" if pct[arq] > 15 else arq for arq in ORDEN_ESTRUCTURAL]
    ax.set_yticks(y)
    ax.set_yticklabels(etiq, fontsize=8.5)
    ax.set_ylim(-0.55, len(ORDEN_ESTRUCTURAL) - 0.45)
    ax.set_xlim(-0.15, 0.26)
    ax.set_title(nom, fontsize=10, pad=8)
    ax.grid(axis='x', color='#efefef', lw=0.55)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)

# Leyenda compacta y pegada a los títulos superiores
handles, labels = axes[0].get_legend_handles_labels()
orden_leg = [2, 0, 3, 1]
fig.legend(
    [handles[i] for i in orden_leg],
    [labels[i] for i in orden_leg],
    loc='upper center',
    bbox_to_anchor=(0.56, 1.01),
    ncol=2,
    frameon=True,
    facecolor='white',
    edgecolor='#e0e0e0',
    fontsize=7.3,
    columnspacing=1.5,
    handletextpad=0.6,
)

# Ajuste de márgenes limpio antes de colocar etiquetas inferiores
fig.tight_layout(rect=[0, 0.12, 1, 0.88], w_pad=2.8)

# Etiqueta del eje X y pie técnico bien separados en la zona inferior reservada
fig.text(
    0.56, 0.085,
    'Cambio en perplexity media (2023–2026* vs. 2019–2022)',
    ha='center', va='center', fontsize=8.5, color='#222222'
)

fig.text(
    0.56, 0.015,
    'Círculo blanco y línea discontinua: cambio bruto y media del dominio sin controlar la longitud. '
    'Círculo negro y línea punteada: con control lineal (OLS sobre log-tokens).\n'
    'El rombo (◆) señala las posiciones donde > 15 % de los mensajes en 2023–2026* superan los 280 caracteres. * 2026 corresponde a un año parcial.',
    ha='center', va='center', fontsize=7.0, color='#555555', style='italic', linespacing=1.35
)

fig.savefig('figura2_pulida_2026.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('Figura 2 pulida (2019–2026*) guardada.')