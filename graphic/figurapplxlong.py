# -*- coding: utf-8 -*-
"""
Figura 2 (1x2):
  - Panel A: El mecanismo (Perplexity media vs. longitud en caracteres, binning partido en 280)
  - Panel B: Expansión de la longitud discursiva (Longitud media en caracteres y % mensajes > 280)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#444444",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
})

NEGRO = "#111111"
GRIS_MEDIO = "#5a5a5a"


def preparar_corpus(ruta_csv: str) -> pd.DataFrame:
    df = pd.read_csv(ruta_csv, low_memory=False)
    col_fecha = "date_dt" if "date_dt" in df.columns else "date"
    df["dt"] = pd.to_datetime(df[col_fecha], utc=True, errors="coerce")

    if "num_caracteres" in df.columns:
        df["chars"] = pd.to_numeric(df["num_caracteres"], errors="coerce")
    elif "text_clean" in df.columns:
        df["chars"] = df["text_clean"].astype(str).str.len()
    else:
        df["chars"] = df["text"].astype(str).str.len()

    df["ppl"] = pd.to_numeric(df["ppl"], errors="coerce")
    df = df.dropna(subset=["dt", "ppl", "chars"]).copy()
    df = df[(df["dt"].dt.year.between(2019, 2026)) & (df["chars"] > 0)].reset_index(drop=True)
    df["anio"] = df["dt"].dt.year.astype(int)
    df["es_largo"] = (df["chars"] > 280).astype(int)
    return df


def calcular_curva_mecanismo(df_dom: pd.DataFrame, q_cortos: int = 9, q_largos: int = 5) -> pd.DataFrame:
    partes = []
    cortos = df_dom[df_dom["chars"] <= 280].copy()
    cortos["bin"] = pd.qcut(cortos["chars"], q=q_cortos, duplicates="drop")
    agg_c = cortos.groupby("bin", observed=True).agg(
        x=("chars", "median"),
        y=("ppl", "mean"),
        sd=("ppl", "std"),
        n=("ppl", "count"),
    ).reset_index(drop=True)
    partes.append(agg_c)

    largos = df_dom[df_dom["chars"] > 280].copy()
    largos["bin"] = pd.qcut(largos["chars"], q=q_largos, duplicates="drop")
    agg_l = largos.groupby("bin", observed=True).agg(
        x=("chars", "median"),
        y=("ppl", "mean"),
        sd=("ppl", "std"),
        n=("ppl", "count"),
    ).reset_index(drop=True)
    partes.append(agg_l)

    res = pd.concat(partes, ignore_index=True).sort_values("x")
    res["se"] = res["sd"].fillna(0) / np.sqrt(res["n"].clip(lower=1))
    return res


A = preparar_corpus("./trabajo python/tweets_python_def.csv")
B = preparar_corpus("./trabajo teletrabajo/tweets_teletrabajo_def.csv")

fig, (axA, axB) = plt.subplots(1, 2, figsize=(8.8, 3.65), dpi=300)

# =====================================================================
# PANEL A: EL MECANISMO
# =====================================================================
for nom, df_dom, col, ls, mk, mfc, zo in [
    ("Dominio técnico", A, NEGRO, "-", "o", NEGRO, 4),
    ("Dominio simbólico-organizativo", B, GRIS_MEDIO, "--", "s", "white", 3),
]:
    curva = calcular_curva_mecanismo(df_dom)
    axA.fill_between(curva["x"], curva["y"] - curva["se"], curva["y"] + curva["se"],
                     color=col, alpha=0.10, lw=0, zorder=zo - 1)
    axA.plot(curva["x"], curva["y"], linestyle=ls, marker=mk, color=col,
             mfc=mfc, mec=col, mew=1.05, lw=1.6, ms=4.2, label=nom, zorder=zo)

axA.axvline(280, color="#666666", linestyle=":", lw=1.0, zorder=1)
axA.text(305, 0.94, "límite de 280", transform=axA.get_xaxis_transform(),
         fontsize=7.8, color="#555555", va="top", ha="left")
axA.set_xscale("log")
axA.set_xlim(22, 4200)
axA.set_xticks([50, 100, 280, 1000, 4000])
axA.set_xticklabels(["50", "100", "280", "1.000", "4.000"], fontsize=8.0)
axA.xaxis.set_minor_locator(ticker.NullLocator())
axA.set_xlabel("Longitud del mensaje en caracteres", fontsize=8.8)
axA.set_ylabel("Perplexity media", fontsize=8.8)
axA.set_title("A. El mecanismo", fontsize=9.8, pad=8)
axA.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e0e0e0", fontsize=7.4)
axA.grid(True, which="major", color="#eaeaea", lw=0.6)
axA.set_axisbelow(True)
for s in ("top", "right"):
    axA.spines[s].set_visible(False)

# =====================================================================
# PANEL B: EXPANSIÓN DE LA LONGITUD DISCURSIVA
# =====================================================================
axB_r = axB.twinx()
anios = sorted(a for a in A["anio"].unique() if (A["anio"] == a).sum() >= 100)
x_idx = np.arange(len(anios))
tiene_2026 = 2026 in anios

if tiene_2026:
    axB.axvspan(x_idx[-1] - 0.45, x_idx[-1] + 0.45, color="#f4f4f4", zorder=0)

# Barras (% > 280 caracteres) en eje derecho
pct_A = [A[A["anio"] == a]["es_largo"].mean() * 100 for a in anios]
pct_B = [B[B["anio"] == a]["es_largo"].mean() * 100 for a in anios]

w = 0.34
bA_main = axB_r.bar(x_idx[:-1] - w / 2, pct_A[:-1], width=w, color="#bdbdbd", alpha=0.75,
                    label="% > 280 (técnico)", zorder=1)
bB_main = axB_r.bar(x_idx[:-1] + w / 2, pct_B[:-1], width=w, color="#e0e0e0", alpha=0.80,
                    label="% > 280 (simbólico-organizativo)", zorder=1)

if tiene_2026:
    axB_r.bar([x_idx[-1] - w / 2], [pct_A[-1]], width=w, color="#bdbdbd", edgecolor="#888888",
              hatch="///", alpha=0.75, zorder=1)
    axB_r.bar([x_idx[-1] + w / 2], [pct_B[-1]], width=w, color="#e0e0e0", edgecolor="#aaaaaa",
              hatch="///", alpha=0.80, zorder=1)

# Líneas (Longitud media en caracteres) en eje izquierdo
handles_l = []
for nom, df_dom, col, ls, mk, mfc, zo in [
    ("Dominio técnico", A, NEGRO, "-", "o", NEGRO, 5),
    ("Dominio simbólico-organizativo", B, GRIS_MEDIO, "--", "s", "white", 4),
]:
    agg = df_dom[df_dom["anio"].isin(anios)].groupby("anio")["chars"].agg(["mean", "std", "count"]).reindex(anios)
    se = agg["std"] / np.sqrt(agg["count"])
    y = agg["mean"].values

    axB.fill_between(x_idx, y - se.values, y + se.values, color=col, alpha=0.10, lw=0, zorder=zo - 1)
    h, = axB.plot(x_idx[:-1], y[:-1], linestyle=ls, marker=mk, color=col,
                  mfc=mfc, mec=col, mew=1.05, lw=1.6, ms=4.2, label=nom, zorder=zo)
    if tiene_2026:
        axB.plot(x_idx[-2:], y[-2:], linestyle=":", color=col, lw=1.3, zorder=zo)
        axB.plot([x_idx[-1]], [y[-1]], marker=mk, color=col, mfc="white", mec=col,
                 mew=1.1, ms=4.4, linestyle="none", zorder=zo + 1)
    handles_l.append(h)

axB.axhline(280, color="#666666", linestyle=":", lw=1.0, zorder=2)
axB.text(0.1, 286, "umbral de 280 caracteres", fontsize=7.6, color="#555555")

axB.set_ylim(115, 368)
axB_r.set_ylim(0, 28)
axB_r.yaxis.set_major_formatter(ticker.PercentFormatter(decimals=0))
axB_r.tick_params(axis="y", colors="#666666", labelsize=7.8)
axB_r.set_ylabel("Mensajes > 280 caracteres (%)", fontsize=8.4, color="#666666")

axB.set_xticks(x_idx)
axB.set_xticklabels([f"{a}*" if a == 2026 else str(a) for a in anios], rotation=45, fontsize=7.8)
axB.set_xlabel("Año", fontsize=8.8)
axB.set_ylabel("Longitud media (caracteres)", fontsize=8.8)
axB.set_title("B. Expansión de la longitud discursiva", fontsize=9.8, pad=8)
axB.grid(axis="y", color="#eaeaea", lw=0.6)
axB.set_axisbelow(True)
axB_r.grid(False)

axB.spines["top"].set_visible(False)
axB.spines["right"].set_visible(False)
axB_r.spines["top"].set_visible(False)
axB_r.spines["left"].set_visible(False)
axB_r.spines["right"].set_color("#666666")

# Leyenda combinada (líneas + barras)
handles_all = handles_l + [bA_main, bB_main]
labels_all = [h.get_label() for h in handles_all]
axB.legend(handles_all, labels_all, loc="upper left", frameon=True,
           facecolor="white", edgecolor="#e0e0e0", fontsize=6.9)

fig.tight_layout(rect=[0, 0.04, 1, 1], w_pad=1.8)
fig.text(0.5, 0.005, "* 2026 corresponde a un año parcial (tramo punteado y barras tramadas).",
         ha="center", fontsize=7.1, color="#555555", style="italic")

fig.savefig("figura_mecanismo_y_expansion.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("✅ Figura guardada en 'figura_mecanismo_y_expansion.png'")