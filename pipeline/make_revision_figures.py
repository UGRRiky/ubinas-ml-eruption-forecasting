"""
================================================================================
 make_revision_figures.py  (v3, revisión Frontiers 2016550)
================================================================================
Figuras de la revisión con el DISEÑO de los scripts originales del autor
(plot_fig5_fig6_split.py / figuras enviadas): mismos colores, tamaños,
etiquetas "a)", barras de fase, columna de parámetros normalizados con
±3 sigma, fotos circulares y cajas de anticipación.

Lo único que cambia respecto a los scripts originales son las FUENTES y las
REGLAS, para que figuras, tablas y texto salgan de la misma corrida:
  - umbrales leídos de reviewer/R5_2019_summary.json (configuración A =
    calibrada en 2023, principal; B = calibrada con la quietud previa de 2019)
  - regla de alerta del pipeline (85 % de las muestras válidas en 6 h), no
    el contador de minutos consecutivos
  - lead times y estado de cada episodio leídos de las tablas R4/R5
  - parámetros normalizados: misma receta visual que los scripts MATLAB
    (bloques de 10 min + suavizado de 10 h + z-score de 30 d), pero con
    ventanas trailing (DISPLAY_MODE = "classic_causal"); con
    DISPLAY_MODE = "pipeline" se dibujan las series z que usa el modelo
  - HMM causal puro (pred_4c_hmm_causal), sin el filtro de visualización

Uso:     python make_revision_figures.py
Salida:  <Pipeline_final_paper>/figures_revision/*.png (300 dpi) y *.pdf

  Fig3_2023_v3           a) fotos + nivel de alerta IGP  b-e) SE, FI, K, SSAM
                         normalizados (pipeline) de las 3 estaciones, 2023
  Fig3_2023_v3_with_oof  igual + f) P(Alert) out-of-fold por estación
  Fig5_performance_v3    a) OOB vs árboles  b) OOB vs min_samples_leaf  c) ROC
                         d-f) 2019: binaria, multiclase, métricas por clase
                         g-i) 2023 out-of-fold: binaria, multiclase, métricas
  Fig6_unrest_v3         a) cronología  b) estado RF / HMM causal
                         c) parámetros normalizados  d) P(>=Unrest) + densidad
  Fig7_alert_v3          a) fotos  b) P(Alert)  c) densidad sobre th_op y
                         lead times  d-e) zooms de junio y julio
  FigS_2023_oof_alerts   P(Alert) out-of-fold 2023 por estación
  FigS_window_sensitivity  SE normalizada y P(Alert) jun-sep 2019, W=10/20/30 d
================================================================================
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as path_effects
from matplotlib.lines import Line2D
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import FancyArrowPatch
from sklearn.metrics import (roc_curve, roc_auc_score, confusion_matrix,
                             precision_recall_fscore_support)

from pathlib import Path
import config as C

try:
    import seaborn as sns
    sns.set_style("ticks")
except ImportError:
    sns = None

# ── Rutas ────────────────────────────────────────────────────────────
INT = C.INTERMEDIATE
REV = INT / "reviewer"
OUT = INT.parent / "figures_revision"
OUT.mkdir(exist_ok=True)
FINAL_CSV = C.BASE_DATA / "ubinas_v16_ub4_2019.csv"
# Carpeta de fotos circulares (la misma de plot_fig5_fig6_split.py)
# Carpeta con material opcional (fotos de episodios, eventos externos). Por defecto data/;
# se puede cambiar con la variable de entorno UBINAS_EXTRA_DIR.
import os
EXTRA_DIR = Path(os.environ.get("UBINAS_EXTRA_DIR", C.BASE_DATA))
IMAGES_FOLDER = str(EXTRA_DIR / "ubinas_eruptive_events_2019")

# ── Estilo (idéntico a los scripts originales) ───────────────────────
plt.rcParams.update({
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15, "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_AREA_EP = "#4E4E4E"
LABELS_4 = ["Quiescence", "Unrest", "Pre-eruptive", "Eruptive"]
SHORT_4 = ["Q", "U", "P", "E"]
C_ENT, C_KURT, C_FI, C_SSAM = "#1565C0", "#C62828", "#2E7D32", "#6A1B9A"
C_ALERT, C_COUNTER, C_SIGNAL, C_DET = "#D32F2F", "#1565C0", "#7BAFD4", "#2CA02C"
C_UB = {"UB1": "#1F77B4", "UB2": "#FF7F0E", "UB4": "#2CA02C"}
C_QUIET, C_UNREST, C_PREERUP, C_ERUPT = "#70AD47", "#FFDF27", "#ED7D31", "#C0392B"
COLORS_4 = [C_QUIET, C_UNREST, C_PREERUP, C_ERUPT]
C_EXP_MARKER, C_EMI_MARKER = "#FF3333", "#FFC107"
C_UNREST_CURVE, C_UNREST_HI = "#E2B47B", "#D98629"
C_THB = "#616161"          # umbral configuración B (línea discontinua gris)
STEP = 5                   # submuestreo solo para dibujar series anuales

# ── Cronología 2019 (igual que el script original) ───────────────────
T_START, T_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31 23:59")
T_QUIET_END = pd.Timestamp("2019-06-17 23:59")
T_UNREST_ON = pd.Timestamp("2019-06-18 00:00")
T_ERUPTIVE = pd.Timestamp("2019-06-24 12:20")
T_CRISIS_END = pd.Timestamp("2019-09-25 23:59")
IGP_SWARM = pd.Timestamp("2019-06-18 14:36")
BG_PHASES = [("Quiescence", T_START, T_QUIET_END, C_QUIET, 0.06),
             ("Unrest", T_UNREST_ON, T_ERUPTIVE, C_UNREST, 0.08),
             ("Eruptive period", T_ERUPTIVE, T_CRISIS_END, C_ERUPT, 0.05),
             ("Post-crisis", T_CRISIS_END, T_END, C_UNREST, 0.05)]


def catalog_2019():
    rows, k = [], 0
    for ev in C.CATALOG_2019:
        if ev.get("override") is None:
            k += 1
            rows.append({"id": f"E{k}", "label": ev["label"], "type": ev["type"],
                         "start": pd.Timestamp(ev["start"]), "end": pd.Timestamp(ev["end"])})
    return pd.DataFrame(rows)


# ══════════════════ HELPERS (del script original) ══════════════════
def add_phase_bands(ax, f=1.0):
    for _, t0, t1, col, a in BG_PHASES:
        ax.axvspan(t0, t1, alpha=a * f, color=col, zorder=0, lw=0)


def add_event_shading(ax, cat, alpha=0.10):
    for _, r in cat.iterrows():
        col = C_ERUPT if r["type"] == "explosion" else C_PREERUP
        ax.axvspan(r["start"], r["end"], alpha=alpha, color=col, zorder=1, lw=0)


def add_datelines(ax):
    ax.axvline(T_QUIET_END, color="k", dashes=(8, 5), lw=0.6, alpha=0.74, zorder=2)
    ax.axvline(T_ERUPTIVE, color=C_ERUPT, dashes=(8, 5), lw=0.6, alpha=0.74, zorder=2)
    ax.axvline(T_CRISIS_END, color=C_AREA_EP, dashes=(8, 5), lw=0.6, alpha=0.4, zorder=2)


def add_panel_label(ax, label, x=-0.032, y=1.03, fs=18):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fs,
            va="top", ha="left", clip_on=False)


def configure_panel(ax, ylabel, is_last=False, label_x=-0.055):
    ax.tick_params(direction="out", length=8, labelsize=14, which="major")
    ax.tick_params(direction="out", length=4, which="minor")
    ax.tick_params(axis="y", which="both", left=True, right=False, labelsize=14)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_minor_locator(mdates.DayLocator([1, 8, 15, 22]))
    ax.set_ylabel(ylabel, fontsize=14)
    ax.yaxis.set_label_coords(label_x, 0.5)
    if not is_last:
        ax.tick_params(labelbottom=False)
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_xlabel("2019", fontsize=13)


def configure_zoom(ax, ylabel):
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_minor_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
    ax.tick_params(direction="out", length=8, which="major", labelsize=11)
    ax.tick_params(direction="out", length=4, which="minor")
    ax.tick_params(labelbottom=True, labelsize=11)
    ax.set_xlabel("Date (2019)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)


def create_volcano_marker():
    import matplotlib.path as mpath
    verts = np.array([(-0.5, -0.5), (0.5, -0.5), (0.3, 0.5), (0.1, 0.3),
                      (-0.1, 0.3), (-0.3, 0.5), (-0.5, -0.5)])
    return mpath.Path(verts)


def dominant_state_bands(times, states, window_hours=6):
    dt_min = window_hours * 60
    bands, i, nn = [], 0, len(times)
    while i < nn:
        t0, j = times[i], i
        while j < nn and (times[j] - t0) < np.timedelta64(dt_min, "m"):
            j += 1
        cv = states[i:j][~np.isnan(states[i:j])]
        if len(cv):
            vals, counts = np.unique(cv.astype(int), return_counts=True)
            bands.append((times[i], times[min(j, nn - 1)], vals[np.argmax(counts)]))
        i = j
    return bands


def parse_image_datetime_v2(filename):
    parts = filename.split("_")
    if len(parts) >= 4:
        dp, tp = parts[2], parts[3]
        try:
            return pd.Timestamp(int(dp[:4]), int(dp[4:6]), int(dp[6:8]), int(tp[:2]), int(tp[2:4]))
        except Exception:
            return None
    return None


def density_above(times, p, valid, th, win=None):
    """Fracción (%) de muestras válidas por encima de th en la ventana trailing
    de 6 h: es la cantidad que usa la regla de declaración del pipeline."""
    win = win or C.PERSIST_MIN
    s = pd.DataFrame({"a": (np.nan_to_num(p, nan=-1) >= th) & valid, "v": valid},
                     index=pd.to_datetime(times)).astype(float)
    s = s.resample("1min").sum()
    r = s.rolling(win, min_periods=1).sum()
    frac = 100 * r["a"] / r["v"].where(r["v"] > 0)
    return frac.reindex(pd.to_datetime(times)).values


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  Guardado: {OUT / name}.png / .pdf")


def load_inputs():
    df = pd.read_csv(FINAL_CSV)
    tcol = [c for c in df.columns if "time" in c.lower() or "date" in c.lower()][0]
    df["Time"] = pd.to_datetime(df[tcol], format="mixed", dayfirst=True)
    df = df.set_index("Time").sort_index()
    df = df[(df.index >= T_START) & (df.index <= T_END)]
    valid = df["valid"].values == 1
    feat = pd.read_parquet(INT / "features_2019.parquet")
    feat["Time"] = pd.to_datetime(feat["Time"])
    feat = feat.set_index("Time").sort_index().reindex(df.index)
    summ = json.load(open(REV / "R5_2019_summary.json"))
    ep = {k: pd.read_csv(REV / f"R5_2019_episode_table_{k}.csv",
                         parse_dates=["onset", "end", "alert_on", "alert_off"])
          for k in ("cal2023", "cal2019")}
    iv = {k: pd.read_csv(REV / f"R4_2019_alert_intervals_{k}.csv",
                         parse_dates=["alert_on", "alert_off"])
          for k in ("cal2023", "cal2019")}
    return df, valid, feat, summ, ep, iv


def unrest_declaration(times, p, valid, th):
    import sustained as S
    dec = S.alert_density(times[valid], np.nan_to_num(p[valid]), th,
                          persist_min=C.PERSIST_MIN, density_frac=C.DENSITY_FRAC)
    ivs = S.declaration_intervals(times[valid], dec)
    return next((a for a, b in ivs if a >= T_QUIET_END), None)


# ══════════════════════════════════════════════════════════════════
#  SERIES DE VISUALIZACIÓN DE LOS PARÁMETROS NORMALIZADOS
# ══════════════════════════════════════════════════════════════════
# "classic_causal" (por defecto): misma receta que los scripts MATLAB de
#   las figuras enviadas (media en bloques de 10 min, suavizado de 60
#   muestras = 10 h, z-score de 30 d sobre la serie suavizada, segundo
#   suavizado), pero con TODAS las ventanas hacia atrás (trailing). Se ve
#   como antes y no usa información futura.
# "pipeline": las series z que entran al modelo (*_inst), solo promediadas
#   en bloques de 10 min.
DISPLAY_MODE = "classic_causal"
BASE_COLS = {"entropy_inst": "entropy_val", "freqidx_inst": "freqidx_val",
             "kurtosis_inst": "kurtosis_val", "ssam_inst": "ssam_val"}
DISPLAY_ANNUAL = dict(pre=60, post=6)    # 10 h antes del z-score + 1 h después (10-min samples)
DISPLAY_ZOOM = dict(pre=12, post=0)      # 2 h, para que no haya desfase visible en los zooms
_RAW_CACHE = {}


def _raw_station(year, station):
    key = (year, station)
    if key not in _RAW_CACHE:
        f = INT / ("stations_2023.parquet" if year == 2023 else "ub4_2019.parquet")
        d = pd.read_parquet(f)
        d["Time"] = pd.to_datetime(d["Time"])
        # 2019 es un solo archivo de UB4 (la estación viene como "UB4_ext"):
        # se filtra por estación solo en 2023
        if year == 2023 and "station" in d:
            d = d[d["station"] == station]
        if d.empty:
            raise ValueError(f"Sin datos crudos para {station} {year} en {f.name}")
        d = d.set_index("Time").sort_index()
        cols = list(BASE_COLS.values())
        _RAW_CACHE[key] = d[cols].where(d["valid"].astype(bool))
    return _RAW_CACHE[key]


def display_z(year, station, pre, post, window_days=30):
    """Devuelve un DataFrame a 10 min con columnas *_inst para dibujar."""
    if DISPLAY_MODE == "pipeline":
        f = pd.read_parquet(INT / f"features_{year}.parquet",
                            columns=["Time", "station", "valid"] + list(BASE_COLS))
        f["Time"] = pd.to_datetime(f["Time"])
        if year == 2023 and "station" in f:
            f = f[f["station"] == station]
        f = f.set_index("Time").sort_index()
        g = f[list(BASE_COLS)].where(f["valid"] == 1)
        return g.resample("10min", label="right", closed="right").mean()
    raw = _raw_station(year, station)
    b10 = raw.resample("10min", label="right", closed="right").mean()   # bloque que termina en t
    out = pd.DataFrame(index=b10.index)
    w = window_days * 144
    for zc, rc in BASE_COLS.items():
        s = b10[rc]
        if pre > 1:
            s = s.rolling(pre, min_periods=max(1, pre // 4)).mean()        # trailing
        ref = s.shift(1).rolling(w, min_periods=144)                        # 30 d hacia atrás
        z = (s - ref.mean()) / ref.std().replace(0, np.nan)
        if post > 1:
            z = z.rolling(post, min_periods=1).mean()                       # trailing
        out[zc] = z
    return out


# ══════════════════════════════════════════════════════════════════
#  FIGURA 5 — rendimiento (estilo de la Fig. 5 enviada, + fila 2023)
# ══════════════════════════════════════════════════════════════════
def _cm_binary(ax, y, yhat, title):
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]:,})", ha="center", va="center",
                    fontsize=10, color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No-Alert", "Alert"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No-Alert", "Alert"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=9)


def _cm_multi(ax, y, yhat, title):
    cm = confusion_matrix(y, yhat, labels=[0, 1, 2, 3])
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(cmn, cmap="Reds", vmin=0, vmax=1.2)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(SHORT_4)
    ax.set_yticks(range(4)); ax.set_yticklabels(SHORT_4)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=9)


def _class_bars(ax, y, yhat):
    pr, rc, f1, n = precision_recall_fscore_support(y, yhat, labels=[0, 1, 2, 3], zero_division=0)
    x = np.arange(4); w = 0.27
    ax.bar(x - w, pr, w, color="#1565C0", label="Precision")
    ax.bar(x, rc, w, color="#2E7D32", label="Recall")
    ax.bar(x + w, f1, w, color="#EF6C00", label="F1")
    for k in range(4):
        ax.text(x[k] - w, max(pr[k], rc[k], f1[k]) + 0.02, f"n={int(n[k]):,}", fontsize=6.5, color="#555555")
    ax.set_xticks(x); ax.set_xticklabels(SHORT_4); ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.3)
    ax.legend(fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)


def fig5():
    print("Figura 5 (v3)")
    oob = pd.read_csv(INT / "oob_curves.csv")
    leaf = pd.read_csv(INT / "leafsize_sensitivity.csv")
    oof = pd.read_parquet(INT / "loso_oof_2023.parquet")
    oof["Time"] = pd.to_datetime(oof["Time"])
    val = pd.read_parquet(INT / "validation_2019.parquet")
    val["Time"] = pd.to_datetime(val["Time"])
    val = val[(val["valid"] == 1) & (val["Time"].dt.year == 2019)]
    th = json.load(open(REV / "R5_2019_summary.json"))["cal2023"]["th_op"]

    fig, axs = plt.subplots(3, 3, figsize=(11, 11.5))
    fig.subplots_adjust(wspace=0.42, hspace=0.5)
    lab = iter("abcdefghi")

    ax = axs[0, 0]
    for mdl, c, mk in [("binary", "#1565C0", "o"), ("multiclass", "#C62828", "o")]:
        d = oob[oob["model"] == mdl]
        ax.plot(d["n_trees"], 100 * d["oob_accuracy"], marker=mk, ms=3, c=c, lw=1.2, label=mdl.capitalize())
    ax.axvline(C.N_TREES, color="grey", ls=":", lw=0.8)
    ax.text(C.N_TREES - 8, ax.get_ylim()[0] + 0.3, f"{C.N_TREES} trees", rotation=90,
            fontsize=7, color="grey", ha="right", va="bottom")
    ax.set_xlabel("Number of trees"); ax.set_ylabel("OOB accuracy [%]"); ax.legend(fontsize=8)

    ax = axs[0, 1]
    for mdl, c in [("binary", "#1565C0"), ("multiclass", "#C62828")]:
        d = leaf[leaf["model"] == mdl]
        ax.plot(d["min_samples_leaf"], 100 * d["oob_accuracy"], marker="s", ms=3.5, c=c, lw=1.2,
                label=mdl.capitalize())
    ax.axvline(C.MIN_LEAF, color="grey", ls="--", lw=0.8)
    ax.text(C.MIN_LEAF * 1.05, ax.get_ylim()[0] + 0.5, f"leaf={C.MIN_LEAF}", rotation=90,
            fontsize=7, color="grey", va="bottom")
    ax.set_xscale("log"); ax.set_xticks([1, 10]); ax.set_xticklabels(["1", "10"])
    ax.set_xlabel("min_samples_leaf"); ax.set_ylabel("OOB accuracy [%]"); ax.legend(fontsize=8)

    ax = axs[0, 2]
    for st, g in oof.groupby("station"):
        fpr, tpr, _ = roc_curve(g["label_bin_op"], g["p_alert"])
        ax.plot(fpr, tpr, c=C_UB.get(st, "k"), lw=1.0,
                label=f"LOSO {st.replace('UB', 'UBI')} (AUC={roc_auc_score(g['label_bin_op'], g['p_alert']):.3f})")
    s4 = val["ref_4class"].values; p = val["p_alert"].fillna(0).values
    for name, m, ypos, c, ls in [("2019 operational", np.ones_like(s4, bool), np.isin(s4, [2, 3]), C_ERUPT, "-"),
                                  ("2019 pre-eruptive", np.isin(s4, [0, 1, 2]), s4 == 2, "#7B1FA2", "--"),
                                  ("2019 eruptive", np.isin(s4, [0, 1, 3]), s4 == 3, "#7B1FA2", ":")]:
        fpr, tpr, _ = roc_curve(ypos[m], p[m])
        ax.plot(fpr, tpr, c=c, ls=ls, lw=1.4, label=f"{name} (AUC={roc_auc_score(ypos[m], p[m]):.3f})")
    ax.plot([0, 1], [0, 1], c="grey", lw=0.5)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(fontsize=6.5, loc="lower right")

    # 2019
    _cm_binary(axs[1, 0], np.isin(s4, [2, 3]).astype(int),
               (val["p_alert_sm"].fillna(0).values >= th).astype(int),
               f"2019, binary (th$_{{op}}$={th:.2f})")
    _cm_multi(axs[1, 1], s4, val["pred_4c"].values.astype(int), "2019, multiclass (4 states)")
    _class_bars(axs[1, 2], s4, val["pred_4c"].values.astype(int))

    # 2023 out-of-fold
    oof = oof.sort_values(["station", "Time"])
    psm = pd.Series(np.nan, index=oof.index)
    for st, g in oof.groupby("station"):
        psm.loc[g.index] = pd.Series(g["p_alert"].values, index=g["Time"]).rolling("60min").mean().values
    pc = oof[[f"p_c{k}" for k in range(4)]].fillna(-1).values.argmax(axis=1)
    _cm_binary(axs[2, 0], oof["label_bin_op"].values, (psm.fillna(0).values >= th).astype(int),
               f"2023 out-of-fold, binary (th$_{{op}}$={th:.2f})")
    _cm_multi(axs[2, 1], oof["state_4c"].values, pc, "2023 out-of-fold, multiclass")
    _class_bars(axs[2, 2], oof["state_4c"].values, pc)

    for ax in axs.flat:
        add_panel_label(ax, f"{next(lab)})", x=-0.2, y=1.1, fs=13)
    save(fig, "Fig5_performance_v3")


# ══════════════════════════════════════════════════════════════════
#  FIGURA 6 — estados y unrest (diseño de Fig5_split_new)
# ══════════════════════════════════════════════════════════════════
def fig6():
    print("Figura 6 (v3)")
    df, valid, feat, summ, _, _ = load_inputs()
    cat = catalog_2019()
    T = df.index; Ta = T.values
    thA, thB = summ["cal2023"]["th_unrest"], summ["cal2019"]["th_unrest"]
    pu = df["p_unrest_sm"].where(valid).values
    decA = unrest_declaration(Ta, pu, valid, thA)
    decB = unrest_declaration(Ta, pu, valid, thB)
    densA = density_above(Ta, pu, valid, thA)

    fig = plt.figure(figsize=(16, 16))
    gs = gridspec.GridSpec(4, 1, height_ratios=[0.1, 0.36, 1.95, 0.65], hspace=0.08, figure=fig)
    ax5 = [fig.add_subplot(gs[i]) for i in range(4)]

    # a) cronología
    ax = ax5[0]
    ax.set_xlim(mdates.date2num(T_START), mdates.date2num(T_END)); ax.set_ylim(0, 12)
    for _, t0, t1, col, _ in BG_PHASES:
        s, e = mdates.date2num(t0), mdates.date2num(t1)
        ax.add_patch(mpatches.Rectangle((s, 0), e - s, 12, facecolor=col, alpha=0.85, edgecolor="none", zorder=2))
    for _, r in cat.iterrows():
        s, e = mdates.date2num(r["start"]), mdates.date2num(r["end"])
        ax.add_patch(mpatches.Rectangle((s, 0), e - s, 12, facecolor=C_ERUPT, alpha=0.7, edgecolor="none", zorder=3))
        if r["type"] == "explosion":
            ax.plot([s, s], [0, 12], color=C_EXP_MARKER, lw=0.8, zorder=5)
    ax.add_patch(mpatches.Rectangle((mdates.date2num(T_START), 0), mdates.date2num(T_END) - mdates.date2num(T_START),
                                    12, facecolor="none", edgecolor="#555555", lw=0.8, zorder=6))
    for lab, t0, t1, _, _ in BG_PHASES:
        ax.text(mdates.date2num(t0 + (t1 - t0) / 2), 6, lab, ha="center", va="center", fontsize=12, zorder=10)
    ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(plt.NullFormatter())
    ax.tick_params(axis="x", direction="out", length=8, labelbottom=False, color="#555555")
    ax.tick_params(axis="y", left=False, labelleft=False)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    add_panel_label(ax, "a)")

    # b) estado predicho: RF sin regularizar y HMM causal
    ax = ax5[1]
    for col, y in [("pred_4c", 1.0), ("pred_4c_hmm_causal", 0.0)]:
        st = df[col].values.astype(float); st[~valid] = np.nan
        for t0, t1, s in dominant_state_bands(Ta, st, window_hours=6):
            t0d, t1d = pd.Timestamp(t0), pd.Timestamp(t1)
            ax.barh(y, (t1d - t0d).total_seconds() / 86400, left=mdates.date2num(t0d), height=0.54,
                    color=COLORS_4[int(s)], alpha=0.85, edgecolor="none", zorder=2)
    for _, r in cat.iterrows():
        ax.axvspan(r["start"], r["end"], alpha=0.15, color=C_ERUPT, zorder=0, lw=0)
    add_datelines(ax)
    ax.set_yticks([0.0, 1.0]); ax.set_yticklabels(["HMM\n(causal)", "RF raw"], fontsize=8.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_ylabel("Predicted state", fontsize=13); ax.yaxis.set_label_coords(-0.082, 0.5)
    ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_minor_locator(mdates.DayLocator([1, 8, 15, 22]))
    ax.tick_params(direction="out", length=8, which="major", labelsize=12); ax.tick_params(labelbottom=False)
    add_panel_label(ax, "b)")

    # c) parámetros normalizados (z del pipeline; media trailing de 6 h solo para dibujar)
    ax = ax5[2]
    add_phase_bands(ax); add_datelines(ax)
    order = [("SE", "entropy_inst", C_ENT), ("FI", "freqidx_inst", C_FI),
             ("K", "kurtosis_inst", C_KURT), ("SSAM", "ssam_inst", C_SSAM)]
    OFFSET, CLIP = 8, 7
    yt = []
    for k, (lab, col, c) in enumerate(order):
        base = (len(order) - 1 - k) * OFFSET; yt.append(base)
        zd = display_z(2019, "UB4", **DISPLAY_ANNUAL)
        zd = zd[(zd.index >= T_START) & (zd.index <= T_END)][col]
        ax.axhline(base, color="gray", lw=0.8, alpha=0.65, zorder=1)
        ax.axhline(base + 3, color=c, lw=0.7, dashes=(8, 5), alpha=0.75, zorder=1)
        ax.axhline(base - 3, color=c, lw=0.7, dashes=(8, 5), alpha=0.75, zorder=1)
        ax.plot(zd.index, base + np.clip(zd.values, -CLIP, CLIP), color=c, lw=0.8, alpha=0.9, zorder=3)
        ax.text(pd.Timestamp("2019-01-10"), base + 3.05, "z = ±3", fontsize=12, color=c, va="bottom")
    ax.set_ylim(-2, 29); ax.set_yticks(yt); ax.set_yticklabels([o[0] for o in order], fontsize=13)
    configure_panel(ax, "Normalized parameters\n(z-score) [σ]")
    add_panel_label(ax, "c)")

    # d) P(>=Unrest) + fracción de las últimas 6 h por encima del umbral
    ax = ax5[3]
    add_phase_bands(ax); add_datelines(ax)
    Ts, pus = T[::STEP], pu[::STEP]
    vm = ~np.isnan(pus)
    ax.fill_between(Ts[vm], 0, pus[vm], color=C_UNREST_CURVE, alpha=0.10, lw=0, zorder=1)
    l1, = ax.plot(Ts, pus, color=C_UNREST_CURVE, lw=0.6, alpha=0.85, zorder=2,
                  label="P($\\geq$ Unrest), 60-min trailing mean")
    l2, = ax.plot(Ts, np.where(np.nan_to_num(pus) >= thA, pus, np.nan), color=C_UNREST_HI, lw=1.1, zorder=3,
                  label="Above th$_{unrest}$")
    ax.axhline(thA, color=C_UNREST_HI, lw=1.0, alpha=0.75, zorder=4)
    ax.axhline(thB, color=C_THB, lw=0.9, dashes=(6, 3), alpha=0.8, zorder=4)
    halo = [path_effects.withStroke(linewidth=3, foreground="white")]
    ax.text(pd.Timestamp("2019-09-25"), thA + 0.09,
            f"th$_{{unrest}}$ = {thA:.3f}  (A, P$_{{99.5}}$ of 2023 quiescence)", fontsize=10.5,
            color=C_UNREST_HI, fontstyle="italic", path_effects=halo, zorder=8)
    ax.text(pd.Timestamp("2019-09-10"), thB - 0.11,
            f"th$_{{unrest}}$ = {thB:.3f}  (B, P$_{{99.5}}$ of pre-crisis 2019 quiescence)", fontsize=10,
            color=C_THB, fontstyle="italic", path_effects=halo, zorder=8)
    ax2 = ax.twinx()
    for sp in ["left", "right", "top", "bottom"]:
        ax2.spines[sp].set_visible(False)
    d_s = densA[::STEP]
    ax2.fill_between(Ts, 0, np.nan_to_num(d_s), color="#9CC3E3", alpha=0.75, lw=0, zorder=0)
    l3, = ax2.plot(Ts, d_s, color="#5791CB", lw=0.8, zorder=1, label="% of last 6 h above th$_{unrest}$")
    ax2.axhline(100 * C.DENSITY_FRAC, color=C_UNREST_HI, dashes=[5, 2], lw=0.9, alpha=0.7)
    ax2.set_ylabel("% of last 6 h\nabove th$_{unrest}$", fontsize=14, color="#5791CB")
    ax2.tick_params(axis="y", labelcolor="#5791CB", labelsize=14)
    ax2.set_ylim(-5, 240); ax2.set_yticks([0, 25, 50, 75, 100])
    for dec, c, txt, y in [(decA, C_DET, "A, 2023 thresholds", 1.33), (decB, C_THB, "B, 2019 thresholds", 1.12)]:
        if dec is not None:
            ax.axvline(dec, color=c, dashes=(8, 5), lw=0.7, zorder=10)
            ax.annotate(f"Unrest declared ({txt})\n{dec:%d %b %H:%M}", xy=(dec, 0.5),
                        xytext=(pd.Timestamp("2019-08-01"), y), fontsize=8.5, ha="center", va="center",
                        color="#1B5E20" if c == C_DET else "#424242",
                        arrowprops=dict(arrowstyle="->", color=c, lw=0.6),
                        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F5E9" if c == C_DET else "#F5F5F5",
                                  ec=c, alpha=0.92, lw=0.6), zorder=20)
    #ax.text(IGP_SWARM, 1.0, "IGP unrest\n18 Jun (VT swarm)", fontsize=8, va="bottom", ha="right")
    ax.annotate(
        "IGP unrest\n18 Jun (VT swarm)",
        xy=(IGP_SWARM, 0.936),
        xytext=(IGP_SWARM - pd.Timedelta(days=40), 1.3),
        fontsize=8,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round", fc="white", ec="0.3", alpha=0.9),
        arrowprops=dict(
            arrowstyle="->",
            color="0.3",
            shrinkA=3,
            shrinkB=2
        )
    )
    ax.axvline(IGP_SWARM, color="k", lw=0.6, ls=":")
    ax.set_ylim(-0.05, 1.45); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(handles=[l1, l2, l3], loc="upper left", fontsize=10, framealpha=0.9)
    configure_panel(ax, "P($\\geq$ Unrest)", is_last=True)
    add_panel_label(ax, "d)")
    for a in ax5:
        a.set_xlim(T_START, T_END)
    save(fig, "Fig6_unrest_v3")


# ══════════════════════════════════════════════════════════════════
#  FIGURA 7 — alerta operacional (diseño de la Fig. 7 enviada)
# ══════════════════════════════════════════════════════════════════
STATUS_TXT = {"fresh": "", "started_during_previous": "†", "inherited": "‡"}


def _spread_positions(xs, min_gap, lo=0.02, hi=0.98):
    """Reparte etiquetas (coordenadas de ejes 0-1) para que no se solapen,
    manteniéndolas lo más cerca posible de su evento."""
    order = np.argsort(xs)
    pos = np.array(xs, float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < min_gap:
                mid = (pos[i] + pos[i - 1]) / 2
                pos[i - 1], pos[i] = mid - min_gap / 2, mid + min_gap / 2
                moved = True
        pos = np.clip(pos, lo, hi)
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out


# Nivel de alerta volcánica del IGP en 2019 (barra del panel a de la Fig. 7).
# VERIFICAR las fechas con los comunicados oficiales del IGP antes de publicar.
ALERT_LEVELS_2019 = [
    (pd.Timestamp("2019-01-01"), pd.Timestamp("2019-06-24 23:59"), "#70AD47", "Green"),
    (pd.Timestamp("2019-06-25"), pd.Timestamp("2019-07-18 23:59"), "#FFDF27", "Yellow"),
    (pd.Timestamp("2019-07-19"), pd.Timestamp("2019-10-21 23:59"), "#ED7D31", "Orange"),
    (pd.Timestamp("2019-10-22"), pd.Timestamp("2019-12-31 23:59"), "#FFDF27", "Yellow"),   # IGP: amarillo desde el 22-oct-2019
]
C_ERUPT_GREY = "#B5BBC7"     # periodos eruptivos, como en la Fig. 3


def _grey_events(ax, cat, alpha=0.6, min_width_h=0):
    for _, r in cat.iterrows():
        t1 = max(r["end"], r["start"] + pd.Timedelta(hours=min_width_h))
        ax.axvspan(r["start"], t1, color=C_ERUPT_GREY, alpha=alpha, zorder=0.5, lw=0)


def fig7():
    print("Figura 7 (v3)")
    df, valid, feat, summ, ep, iv = load_inputs()
    cat = catalog_2019()
    T = df.index; Ta = T.values
    thA, thB = summ["cal2023"]["th_op"], summ["cal2019"]["th_op"]
    p = df["p_alert_sm"].where(valid).values
    densA = density_above(Ta, p, valid, thA)
    epA = ep["cal2023"].copy(); epA["id"] = cat["id"].values; epA["type"] = cat["type"].values
    ivA = iv["cal2023"]
    vmk = create_volcano_marker()

    fig = plt.figure(figsize=(16, 18.5))
    outer = gridspec.GridSpec(3, 1, height_ratios=[2.0, 1.05, 1.0], hspace=0.30, figure=fig)
    top = outer[0].subgridspec(2, 1, height_ratios=[0.9, 1.1], hspace=0.02)   # a) y b) casi pegados
    ax_a = fig.add_subplot(top[0]); ax_b = fig.add_subplot(top[1])
    ax_c = fig.add_subplot(outer[1])
    bot = outer[2].subgridspec(1, 2, wspace=0.18)
    ax_d = fig.add_subplot(bot[0]); ax_e = fig.add_subplot(bot[1])

    # a) fotos + barra del nivel de alerta del IGP + iconos de los episodios
    ax = ax_a
    ax.set_xlim(mdates.date2num(T_START), mdates.date2num(T_END)); ax.set_ylim(0, 100)
    by, bh = 0, 7
    for t0, t1, col, _ in ALERT_LEVELS_2019:
        s, e = mdates.date2num(t0), mdates.date2num(t1)
        ax.add_patch(mpatches.Rectangle((s, by), e - s, bh, facecolor=col, alpha=0.9, edgecolor="none", zorder=2))
    for _, r in cat.iterrows():
        s, e = mdates.date2num(r["start"]), mdates.date2num(r["end"])
        ax.add_patch(mpatches.Rectangle((s, by), max(e - s, 0.4), bh, facecolor=C_ERUPT_GREY, alpha=0.8,
                                        edgecolor="none", zorder=3))
        if r["type"] == "explosion":
            ax.plot([s, s], [by, by + bh], color=C_EXP_MARKER, lw=0.8, zorder=5)
    ax.add_patch(mpatches.Rectangle((mdates.date2num(T_START), by), mdates.date2num(T_END) - mdates.date2num(T_START),
                                    bh, facecolor="none", edgecolor="#555555", lw=0.8, zorder=6))
    my = by + bh + 3
    for _, r in cat.iterrows():
        exp = r["type"] == "explosion"
        ax.scatter(mdates.date2num(r["start"]), my, marker=vmk, s=70,
                   color=C_EXP_MARKER if exp else C_EMI_MARKER,
                   edgecolor="darkred" if exp else "black", linewidth=0.4, zorder=7 + exp)
    imgs = []
    for kind, colr in [("EXP", C_EXP_MARKER), ("EMI", C_EMI_MARKER)]:
        for ip in sorted(glob.glob(os.path.join(IMAGES_FOLDER, f"UBI_{kind}_2019*_circle.png"))):
            dt = parse_image_datetime_v2(os.path.basename(ip))
            if dt is not None and dt.date() != pd.Timestamp("2019-07-17").date():
                imgs.append((dt, ip, colr))
    imgs.sort()
    if imgs:
        pad = (T_END - T_START) * 0.05
        x0, x1 = T_START + pad, T_END - pad
        stepx = (x1 - x0) / max(len(imgs) - 1, 1)
        for i, (dt, ip, colr) in enumerate(imgs):
            xp = x0 + i * stepx
            try:
                ax.add_artist(AnnotationBbox(OffsetImage(plt.imread(ip), zoom=0.16),
                                             (mdates.date2num(xp), 64), frameon=False, pad=0, zorder=10))
                t = ax.text(mdates.date2num(xp), 78, dt.strftime("%Y-%m-%d %H:%M"), fontsize=8,
                            ha="center", va="bottom", rotation=20, zorder=15)
                t.set_path_effects([path_effects.withStroke(linewidth=3, foreground="white"), path_effects.Normal()])
                ax.add_patch(FancyArrowPatch((mdates.date2num(xp), 51), (mdates.date2num(dt), my + 3),
                                             connectionstyle="arc3,rad=0.15", arrowstyle="-|>",
                                             mutation_scale=7, lw=0.6, color=colr, alpha=0.8, zorder=8))
            except Exception as e:
                print(f"  foto con error {ip}: {e}")
    else:
        print(f"  (sin fotos en {IMAGES_FOLDER}; el panel a) queda solo con marcadores)")
    ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(plt.NullFormatter())
    ax.tick_params(axis="x", direction="out", length=0, labelbottom=False)
    ax.tick_params(axis="y", left=False, labelleft=False)
    for sp in ["top", "right", "left", "bottom"]:
        ax.spines[sp].set_visible(False)
    ax.legend(handles=[Line2D([0], [0], marker=vmk, color="w", markerfacecolor=C_EXP_MARKER,
                              markeredgecolor="darkred", markersize=10, label="Explosion"),
                       Line2D([0], [0], marker=vmk, color="w", markerfacecolor=C_EMI_MARKER,
                              markeredgecolor="black", markersize=10, label="Emission"),
                       mpatches.Patch(facecolor=C_ERUPT_GREY, label="Eruptive period")] +
                      [mpatches.Patch(facecolor=c, label=f"{lab} alert level (IGP)")
                       for _, _, c, lab in ALERT_LEVELS_2019[:3]],
              loc="upper left", bbox_to_anchor=(0.0, 0.40), ncol=3, fontsize=9, framealpha=0.9)
    add_panel_label(ax, "a)")

    # b) P(Alert): sin fondos de fase; periodos eruptivos en gris
    ax = ax_b
    _grey_events(ax, cat, min_width_h=12)
    Ts, ps = T[::STEP], p[::STEP]
    vm = ~np.isnan(ps)
    ax.fill_between(Ts[vm], 0, ps[vm], color=C_SIGNAL, alpha=0.6, lw=0, zorder=1)
    ax.plot(Ts, ps, color=C_SIGNAL, lw=0.3, alpha=0.3, zorder=2, label="P(Alert), 60-min trailing mean")
    ax.plot(Ts, np.where(np.nan_to_num(ps) >= thA, ps, np.nan), color=C_ALERT, lw=1.1, zorder=4,
            label="Above th$_{op}$")
    for a0, a1 in zip(ivA["alert_on"], ivA["alert_off"]):
        ax.axvspan(a0, a1, alpha=0.12, color=C_DET, zorder=0, lw=0)
    ax.axhline(thA, color=C_ALERT, lw=1.0, alpha=0.7, zorder=4)
    ax.axhline(thB, color=C_THB, lw=0.9, dashes=(6, 3), alpha=0.8, zorder=4)
    halo = [path_effects.withStroke(linewidth=3, foreground="white")]
    ax.text(pd.Timestamp("2019-03-05"), thA - 0.08,
            f"th$_{{op}}$ = {thA:.2f}  (A, calibrated on 2023)", fontsize=11, color=C_ALERT,
            fontstyle="italic", path_effects=halo, zorder=8)
    ax.text(pd.Timestamp("2019-03-05"), thB + 0.03,
            f"th$_{{op}}$ = {thB:.2f}  (B, pre-crisis 2019 quiescence)", fontsize=10, color=C_THB,
            fontstyle="italic", path_effects=halo, zorder=8)
    ax.set_ylim(-0.05, 1.15)
    ax.legend(handles=[mpatches.Patch(color=C_SIGNAL, alpha=0.6, label="P(Alert), 60-min trailing mean"),
                       Line2D([], [], color=C_ALERT, lw=1.1, label="Above th$_{op}$ (A)"),
                       mpatches.Patch(color=C_DET, alpha=0.25, label="Alert declared (A)"),
                       mpatches.Patch(color=C_ERUPT_GREY, label="Eruptive period")],
              loc="upper left", fontsize=10, framealpha=0.9, ncol=2)
    configure_panel(ax, "P(Alert)"); add_panel_label(ax, "b)", y=1.0)

    # c) % de las últimas 6 h sobre th_op + lead times con flechas desde arriba
    ax = ax_c
    _grey_events(ax, cat, min_width_h=12)
    d_s = densA[::STEP]
    ax.plot(Ts, d_s, color=C_COUNTER, lw=0.8, zorder=2, label="% of last 6 h above th$_{op}$")
    ax.plot(Ts, np.where(np.nan_to_num(d_s) >= 100 * C.DENSITY_FRAC, d_s, np.nan), color=C_DET, lw=1.0,
            zorder=3, label=f"Criterion met (≥ {100 * C.DENSITY_FRAC:.0f} % of 6 h)")
    ax.axhline(100 * C.DENSITY_FRAC, color=C_DET, ls="--", lw=1.0, alpha=0.7, zorder=4)
    ax.set_xlim(T_START, T_END); ax.set_ylim(-3, 112); ax.set_yticks([0, 50, 100])
    e = epA.reset_index(drop=True)
    x0n, x1n = mdates.date2num(T_START), mdates.date2num(T_END)
    xf = [(mdates.date2num(t) - x0n) / (x1n - x0n) for t in e["onset"]]
    xlab = _spread_positions(xf, min_gap=0.068)
    for i, r in e.iterrows():
        col = C_ERUPT if r["type"] == "explosion" else C_PREERUP
        ax.axvline(r["onset"], color=col, lw=0.9, ls="--", alpha=0.9, zorder=5)
        if pd.notna(r["lead_h"]):
            lbl = f"{r['id']} {r['lead_h']:.1f} h{STATUS_TXT.get(r['status'], '')}"
            fc = col if r["status"] == "fresh" else "white"
            tc = "white" if (r["status"] == "fresh" and col == C_ERUPT) else "black"
            ec = col
        else:
            lbl, fc, tc, ec = f"{r['id']} no alert", "#BDBDBD", "black", "#757575"
        ax.annotate(lbl, xy=(r["onset"], 111), xycoords="data",
                    xytext=(xlab[i], 1.13 + 0.07 * (i % 2)), textcoords="axes fraction",
                    fontsize=8, fontweight="bold", ha="center", va="bottom", color=tc,
                    bbox=dict(boxstyle="round,pad=0.22", fc=fc, ec=ec, alpha=0.95, lw=0.8),
                    arrowprops=dict(arrowstyle="-|>", color=ec, lw=0.8, mutation_scale=8,
                                    shrinkA=0, shrinkB=0),
                    annotation_clip=False, zorder=10)
    ax.text(pd.Timestamp("2019-03-05"), 100 * C.DENSITY_FRAC + 3,
            f"Declaration rule: ≥ {100 * C.DENSITY_FRAC:.0f} % of valid samples in 6 h",
            fontsize=11, color=C_DET, fontstyle="italic",
            path_effects=[path_effects.withStroke(linewidth=3, foreground="white")])
    ax.text(0.005, 1.06, "Filled box: fresh alert;  † activated during the previous episode;  ‡ inherited",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color="#424242")
    ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
    configure_panel(ax, "% of last 6 h\nabove th$_{op}$", is_last=True)
    add_panel_label(ax, "c)", y=1.24)

    # d-e) zooms
    order = [("SE", "entropy_inst", C_ENT), ("FI", "freqidx_inst", C_FI),
             ("K", "kurtosis_inst", C_KURT), ("SSAM", "ssam_inst", C_SSAM)]

    def zoom(ax, t0, t1, letter):
        _grey_events(ax, cat, alpha=0.55)
        for a0, a1 in zip(ivA["alert_on"], ivA["alert_off"]):
            if a1 >= t0 and a0 <= t1:
                ax.axvspan(a0, a1, alpha=0.15, color=C_DET, zorder=0, lw=0)
        yt = []
        for k, (lab, col, c) in enumerate(order):
            base = (len(order) - 1 - k) * 6; yt.append(base)
            zd = display_z(2019, "UB4", **DISPLAY_ZOOM)[col]
            zd = zd[(zd.index >= t0) & (zd.index <= t1)]
            ax.axhline(base, color="gray", lw=0.8, alpha=0.6, zorder=1)
            ax.plot(zd.index, base + np.clip(zd.values, -4, 4), color=c, lw=1.0, zorder=3)
        ax.set_yticks(yt); ax.set_yticklabels([o[0] for o in order], fontsize=11)
        ee = epA[(epA["onset"] >= t0) & (epA["onset"] <= t1)].reset_index(drop=True)
        for i, r in ee.iterrows():
            col = C_ERUPT if r["type"] == "explosion" else C_PREERUP
            ax.axvline(r["onset"], color=col, dashes=(6, 3), lw=0.9, zorder=4)
            if pd.isna(r["alert_on"]):
                continue
            ax.axvline(r["alert_on"], color="#1B5E20", lw=1.2, zorder=5)
            ax.text(r["alert_on"], -3.2, f"{r['alert_on']:%d-%b %H:%M}", rotation=90, fontsize=8,
                    color="#1B5E20", ha="right", va="bottom")
            y = 19.5 - 2.2 * (i % 3)
            ax.annotate("", xy=(r["onset"], y), xytext=(r["alert_on"], y),
                        arrowprops=dict(arrowstyle="<->", color="#1B5E20", lw=0.8))
            ax.text(r["alert_on"] + (r["onset"] - r["alert_on"]) / 2, y + 0.35,
                    f"+{r['lead_h']:.1f} h{STATUS_TXT.get(r['status'], '')}", fontsize=9, ha="center",
                    va="bottom", color="#1B5E20", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#E8F5E9", ec="#1B5E20", lw=0.6))
        ax.set_xlim(t0, t1); ax.set_ylim(-3.5, 22)
        configure_zoom(ax, "Normalized parameters (z-score) [σ]")
        add_panel_label(ax, letter, x=-0.07)

    zoom(ax_d, pd.Timestamp("2019-06-15"), pd.Timestamp("2019-06-27"), "d)")
    zoom(ax_e, pd.Timestamp("2019-07-12"), pd.Timestamp("2019-07-26"), "e)")
    for a in (ax_a, ax_b, ax_c):
        a.set_xlim(T_START, T_END)
    save(fig, "Fig7_alert_v3")


# ══════════════════════════════════════════════════════════════════
#  FIGURA 3 — 2023: fotos + nivel de alerta + parámetros normalizados
#  (diseño de plot_fig2_paper_v3_.py sin los paneles de SE cruda y
#  Decay Ratio, igual que la Fig. 3 enviada)
# ══════════════════════════════════════════════════════════════════
F3_IMAGES = str(EXTRA_DIR / "ubinas_eruptive_events")
F3_PERIODS = str(C.CATALOG_2023_FILE)
F3_EXTERNAL = str(EXTRA_DIR / "others_fount5.csv")
F3_ALERT_LEVELS = [   # nivel de alerta volcánica del IGP (barra del panel a)
    (pd.Timestamp("2022-12-31"), pd.Timestamp("2023-05-16 23:59:59"), "#70AD47", "Green"),
    (pd.Timestamp("2023-05-17"), pd.Timestamp("2023-06-30 23:59:59"), "#FFDF27", "Yellow"),
    (pd.Timestamp("2023-07-01"), pd.Timestamp("2023-11-05 23:59:59"), "#ED7D31", "Orange"),
    (pd.Timestamp("2023-11-06"), pd.Timestamp("2024-01-01"), "#FFDF27", "Yellow"),
]
F3_C = {"explosion": "#FF3333", "emission": "#FFC107", "eruptive": "#B5BBC7",
        "ref": "#000000", "lahar": "#540905", "vt": "#0000F7"}
F3_REF_DATE = pd.Timestamp("2023-05-17")
F3_T0, F3_T1 = pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")


def _f3_configure(ax, ylabel, is_last=False, label_x=-0.035):
    ax.tick_params(direction="out", length=8, labelsize=14, which="major")
    ax.tick_params(direction="out", length=4, which="minor")
    ax.tick_params(axis="y", which="both", left=True, right=False, labelsize=14)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_minor_locator(mdates.DayLocator([1, 8, 15, 22]))
    ax.set_ylabel(ylabel, fontsize=14)
    ax.yaxis.set_label_coords(label_x, 0.5)
    if not is_last:
        ax.tick_params(labelbottom=False)
    else:
        loc = mdates.MonthLocator()
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.xaxis.set_minor_locator(mdates.WeekdayLocator())
        ax.set_xlabel("Month", fontsize=14)


def _f3_add_lines(ax, periods, external):
    for _, p in periods.iterrows():
        ax.axvspan(p["inicio"], p["fin"], color=F3_C["eruptive"], alpha=0.60, zorder=1, lw=0)
    for _, e in external.iterrows():
        et = str(e["EventType"]).lower()
        col = F3_C["lahar"] if "lahar" in et else (F3_C["vt"] if ("vt" in et or "sismo" in et or "earthquake" in et) else None)
        if col:
            ax.axvline(e["DateTime"], color=col, lw=0.85, alpha=0.85, ls="--", zorder=2)
    ax.axvline(F3_REF_DATE, color=F3_C["ref"], lw=1.0, alpha=0.8, ls="--", zorder=2)


def fig3(with_oof_panel=False):
    """Fig. 3 v3. with_oof_panel=True añade un panel f) con la P(Alert)
    out-of-fold de cada estación (alternativa a la Figura S4)."""
    name = "Fig3_2023_v3_with_oof" if with_oof_panel else "Fig3_2023_v3"
    print(f"Figura 3 (v3){' + panel out-of-fold' if with_oof_panel else ''}")
    vmk = create_volcano_marker()
    periods = pd.read_csv(F3_PERIODS, sep=";", parse_dates=["inicio", "fin"])
    exps = periods[periods["tipo_evento"] == "explosion"]
    emis = periods[periods["tipo_evento"] == "emision"]
    try:
        ext = pd.read_csv(F3_EXTERNAL, parse_dates=["DateTime"])
        ext = ext[(ext["DateTime"] >= F3_T0) & (ext["DateTime"] <= F3_T1)]
    except Exception as e:
        print(f"  sin eventos externos ({e})")
        ext = pd.DataFrame(columns=["DateTime", "EventType"])
    lahars = ext[ext["EventType"].str.lower().str.contains("lahar", na=False)]
    vts = ext[ext["EventType"].str.lower().str.contains("vt|sismo|earthquake", na=False, regex=True)]

    # parámetros normalizados del pipeline (z causal 30 d + media trailing 60 min),
    # promediados en bloques de 10 min que terminan en cada marca (solo para dibujar)
    feat = pd.read_parquet(INT / "features_2023.parquet",
                           columns=["Time", "station", "valid", "entropy_inst", "freqidx_inst",
                                    "kurtosis_inst", "ssam_inst"])
    feat["Time"] = pd.to_datetime(feat["Time"])
    zst = {}
    for st, g in feat.groupby("station"):
        g = g.set_index("Time").sort_index()
        g = g[["entropy_inst", "freqidx_inst", "kurtosis_inst", "ssam_inst"]].where(g["valid"] == 1)
        zst[st] = (g.resample("10min", label="right", closed="right").mean()
                   if DISPLAY_MODE == "pipeline" else display_z(2023, st, **DISPLAY_ANNUAL))

    n_rows = 6 if with_oof_panel else 5
    ratios = [2.5, 1.4, 1.4, 1.4, 1.4] + ([1.4] if with_oof_panel else [])
    fig = plt.figure(figsize=(16, 19.6 + (3.4 if with_oof_panel else 0)), dpi=300)   # recortado queda ~13.7 x 16.3 in, como Fig3_split_new
    gs = fig.add_gridspec(n_rows, 1, height_ratios=ratios, hspace=0.041)
    ax_a = fig.add_subplot(gs[0])
    axs = [fig.add_subplot(gs[i]) for i in range(1, n_rows)]   # estilo "ticks", fondo blanco

    # a) fotos + barra de nivel de alerta
    ax = ax_a
    ax.set_xlim(F3_T0, F3_T1); ax.set_ylim(0, 100)
    by, bh = 0, 6
    for t0, t1, col, _ in F3_ALERT_LEVELS:
        s, e = mdates.date2num(t0), mdates.date2num(t1)
        ax.add_patch(mpatches.Rectangle((s, by), e - s, bh, facecolor=col, alpha=0.9, edgecolor="none", zorder=2))
    for _, p in periods.iterrows():
        s, e = mdates.date2num(p["inicio"]), mdates.date2num(p["fin"])
        ax.add_patch(mpatches.Rectangle((s, by), e - s, bh, facecolor=F3_C["eruptive"], alpha=0.6,
                                        edgecolor="none", zorder=3))
    s, e = mdates.date2num(pd.Timestamp("2023-01-01 01:59:59")), mdates.date2num(pd.Timestamp("2023-12-31 17:59:59"))
    ax.add_patch(mpatches.Rectangle((s, by), e - s, bh, facecolor="none", edgecolor="#555555", lw=0.8, zorder=6))
    for _, x in exps.iterrows():
        xp = mdates.date2num(x["inicio"])
        ax.plot([xp, xp], [by, by + bh], color=F3_C["explosion"], lw=0.8, alpha=0.9, zorder=5)
    my = by + bh + 2
    for _, x in emis.iterrows():
        ax.scatter(x["inicio"], my, marker=vmk, s=60, color=F3_C["emission"], edgecolor="black", linewidth=0.3, zorder=6)
    for _, x in exps.iterrows():
        ax.scatter(x["inicio"], my, marker=vmk, s=60, color=F3_C["explosion"], edgecolor="darkred", linewidth=0.3, zorder=7)
    for _, x in lahars.iterrows():
        xp = mdates.date2num(x["DateTime"])
        ax.plot([xp, xp], [by, by + bh], color=F3_C["lahar"], lw=0.8, alpha=0.9, zorder=5)
        ax.scatter(x["DateTime"], my, marker="v", s=60, color=F3_C["lahar"], edgecolor="black", linewidth=0.3, zorder=8)
    for _, x in vts.iterrows():
        isvt = "vt" in str(x["EventType"]).lower()
        xp = mdates.date2num(x["DateTime"])
        ax.plot([xp, xp], [by, by + bh], color=F3_C["vt"], lw=0.8, alpha=0.9, zorder=5)
        ax.scatter(x["DateTime"], my, marker="v" if isvt else "*", s=60 if isvt else 100,
                   color=F3_C["vt"], edgecolor="black", linewidth=0.3, zorder=8)
    imgs = []
    for kind, colr in [("EXP", F3_C["explosion"]), ("EMI", F3_C["emission"])]:
        for ip in sorted(glob.glob(os.path.join(F3_IMAGES, f"UBI_{kind}_*_circle.png"))):
            dt = parse_image_datetime_v2(os.path.basename(ip))
            if dt is not None:
                imgs.append((dt, ip, colr))
    imgs.sort()
    if imgs:
        pad = (F3_T1 - F3_T0) * 0.02
        p0, p1 = F3_T0 + pad, F3_T1 - pad
        ntop = (len(imgs) + 1) // 2; nbot = len(imgs) - ntop
        xs_top = [p0 + i * (p1 - p0) / max(ntop - 1, 1) for i in range(ntop)]
        xs_bot = [p0 + i * (p1 - p0) / max(nbot - 1, 1) for i in range(nbot)]
        for i, (dt, ip, colr) in enumerate(imgs):
            ry, xp = (78, xs_top[i]) if i < ntop else (42, xs_bot[i - ntop])
            try:
                ax.add_artist(AnnotationBbox(OffsetImage(plt.imread(ip), zoom=0.14),
                                             (mdates.date2num(xp), ry), frameon=False, pad=0, zorder=10))
                t = ax.text(mdates.date2num(xp), ry + 9, dt.strftime("%Y-%m-%d %H:%M"), fontsize=9,
                            ha="center", va="bottom", rotation=25, zorder=15)
                t.set_path_effects([path_effects.withStroke(linewidth=3, foreground="white"), path_effects.Normal()])
                ax.add_patch(FancyArrowPatch((mdates.date2num(xp), ry - 8), (mdates.date2num(dt), my + 3),
                                             connectionstyle="arc3,rad=0.15", arrowstyle="-|>", mutation_scale=6,
                                             lw=0.5, color=colr, alpha=0.8, zorder=8))
            except Exception as e:
                print(f"  foto con error {ip}: {e}")
    else:
        print(f"  (sin fotos en {F3_IMAGES})")
    ax.set_xlim(mdates.date2num(F3_T0), mdates.date2num(F3_T1))
    ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(plt.NullFormatter())
    ax.tick_params(axis="x", direction="out", length=7, labelbottom=False, color="#555555")
    ax.tick_params(axis="y", left=False, labelleft=False)
    for sp in ["top", "left", "right"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#555555"); ax.spines["bottom"].set_linewidth(0.8)
    add_panel_label(ax, "a)")

    # b-e) parámetros normalizados
    specs = [("entropy_inst", "Normalized SE\n(z-score) [σ]", [-3, 0, 3], (-6, 9)),
             ("freqidx_inst", "Normalized FI\n(z-score) [σ]", [-3, 0, 3], (-4.7, 5.6)),
             ("kurtosis_inst", "Normalized K\n(z-score) [σ]", [-3, 0, 3, 6], (-4, 9)),
             ("ssam_inst", "Normalized SSAM\n(z-score) [σ]", [0, 6, 12], (-4, 18))]
    for k, (col, ylab, yt, yl) in enumerate(specs):
        ax = axs[k]
        ax.set_xlim(F3_T0, F3_T1)
        _f3_add_lines(ax, periods, ext)
        ax.axhspan(-3, 3, color="#DDDDDD", alpha=0.25, zorder=0)
        ax.axhline(3, color="#C62828", lw=0.9, alpha=0.8, dashes=(8, 5), zorder=1)
        ax.axhline(-3, color="#C62828", lw=0.9, alpha=0.8, dashes=(8, 5), zorder=1)
        ax.axhline(0, color="gray", lw=0.4, alpha=0.5, zorder=1)
        for st in ("UB1", "UB2", "UB4"):
            if st in zst:
                ax.plot(zst[st].index, zst[st][col], color=C_UB[st], lw=1.2, alpha=0.85,
                        label=st.replace("UB", "UBI"))
        if yl:
            ax.set_ylim(*yl)
        ax.set_yticks(yt)
        #if k == 0:
        ax.text(pd.Timestamp("2023-03-07"), 3.3, "z = ±3", fontsize=14, color="#C62828", ha="left", va="bottom")
        _f3_configure(ax, ylab, is_last=(k == len(specs) - 1 and not with_oof_panel))
        add_panel_label(ax, "bcde"[k] + ")")

    # f) opcional: P(Alert) out-of-fold de cada estación
    if with_oof_panel:
        import sustained as S
        ax = axs[4]
        ax.set_xlim(F3_T0, F3_T1)
        _f3_add_lines(ax, periods, ext)
        oof = pd.read_parquet(INT / "loso_oof_2023.parquet", columns=["Time", "station", "p_alert"])
        oof["Time"] = pd.to_datetime(oof["Time"])
        th = json.load(open(REV / "R1_thresholds_2023.json"))["th_op_2023"]
        for j, st in enumerate(("UB1", "UB2", "UB4")):
            g = oof[oof["station"] == st].sort_values("Time")
            if g.empty:
                continue
            ps = pd.Series(g["p_alert"].values, index=g["Time"]).rolling("60min").mean()
            pr = ps.resample("10min", label="right", closed="right").mean()
            ax.plot(pr.index, pr.values, color=C_UB[st], lw=0.9, alpha=0.8)
            dec = S.alert_density(ps.index.values, ps.fillna(0).values, th,
                                  persist_min=C.PERSIST_MIN, density_frac=C.DENSITY_FRAC)
            for a0, a1 in S.declaration_intervals(ps.index.values, dec):
                ax.axvspan(a0, a1, ymin=0.93 - 0.05 * j, ymax=0.97 - 0.05 * j, color=C_UB[st], lw=0)
        ax.axhline(th, color=C_ALERT, lw=1.0, alpha=0.8)
        ax.text(pd.Timestamp("2023-02-01"), th + 0.03, f"th$_{{op}}$ = {th:.2f} (A)", fontsize=11,
                color=C_ALERT, fontstyle="italic")
        ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.5, 1.0])
        _f3_configure(ax, "P(Alert)\nout-of-fold", is_last=True)
        add_panel_label(ax, "f)")

    legend_elements = [
        Line2D([0], [0], color=C_UB["UB1"], lw=1.2, label="UBI1"),
        Line2D([0], [0], color=C_UB["UB2"], lw=1.2, label="UBI2"),
        Line2D([0], [0], color=C_UB["UB4"], lw=1.2, label="UBI4"),
        mpatches.Rectangle((0, 0), 1, 1, facecolor=F3_C["eruptive"], alpha=0.3, label="Eruptive Period"),
        Line2D([0], [0], marker=vmk, color="w", markerfacecolor=F3_C["explosion"], markeredgecolor="darkred",
               markersize=10, label="Explosions"),
        Line2D([0], [0], marker=vmk, color="w", markerfacecolor=F3_C["emission"], markeredgecolor="black",
               markersize=10, label="Emissions"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor=F3_C["vt"], markeredgecolor="black",
               markersize=8, label="VT swarm"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor=F3_C["lahar"], markeredgecolor="black",
               markersize=8, label="Wind noise"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=F3_C["vt"], markeredgecolor="black",
               markersize=10, label="M5.4 Eq.(Chivay)")]
    # 4.ª columna: colores de la barra del panel a) = nivel de alerta del IGP (pedido del Revisor 2)
    legend_elements += [mpatches.Patch(facecolor=c, label=f"{lab} alert (IGP)")
                        for _, _, c, lab in F3_ALERT_LEVELS[:3]]
    axs[0].legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(0.995, 0.98), ncol=4,
                  fontsize=9, framealpha=0.9, columnspacing=1.0, handletextpad=0.5)
    save(fig, name)


# ══════════════════════════════════════════════════════════════════
#  FIGURAS SUPLEMENTARIAS (mismo estilo)
# ══════════════════════════════════════════════════════════════════
def figS_2023():
    print("Figura S (2023 out-of-fold)")
    import sustained as S
    oof = pd.read_parquet(INT / "loso_oof_2023.parquet")
    oof["Time"] = pd.to_datetime(oof["Time"])
    th = json.load(open(REV / "R1_thresholds_2023.json"))["th_op_2023"]
    cat = C.load_catalog_2023()
    sts = sorted(oof["station"].unique())
    fig, axs = plt.subplots(len(sts), 1, figsize=(16, 3.2 * len(sts)), sharex=True,
                            gridspec_kw={"hspace": 0.12})
    for k, (ax, st) in enumerate(zip(np.atleast_1d(axs), sts)):
        g = oof[oof["station"] == st].sort_values("Time")
        psm = pd.Series(g["p_alert"].values, index=g["Time"]).rolling("60min").mean()
        ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-05-16 23:59"), color=C_QUIET, alpha=0.06, lw=0)
        ax.axvspan(pd.Timestamp("2023-05-17"), pd.Timestamp("2023-12-31 23:59"), color=C_UNREST, alpha=0.08, lw=0)
        for ev in cat:
            col = C_ERUPT if ev["type"] == "explosion" else C_PREERUP
            ax.axvspan(ev["start"], ev["end"], color=col, alpha=0.15, lw=0)
        pr = psm.resample(f"{STEP}min").mean()      # los huecos quedan como NaN
        x, y = pr.index, pr.values
        ax.fill_between(x, 0, y, where=~np.isnan(y), color=C_SIGNAL, alpha=0.6, lw=0)
        ax.plot(x, np.where(np.nan_to_num(y) >= th, y, np.nan), color=C_ALERT, lw=1.0)
        ax.axhline(th, color=C_ALERT, lw=1.0, alpha=0.7)
        dec = S.alert_density(psm.index.values, psm.fillna(0).values, th,
                              persist_min=C.PERSIST_MIN, density_frac=C.DENSITY_FRAC)
        for a0, a1 in S.declaration_intervals(psm.index.values, dec):
            ax.axvspan(a0, a1, ymin=0.92, ymax=1.0, color=C_DET, lw=0)
        ax.set_ylim(-0.05, 1.12)
        ax.set_ylabel(f"{st.replace('UB', 'UBI')}\nP(Alert)", fontsize=14)
        ax.tick_params(direction="out", length=8, labelsize=13)
        add_panel_label(ax, f"{'abc'[k]})")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b")); ax.set_xlabel("2023", fontsize=13)
    np.atleast_1d(axs)[0].legend(handles=[
        mpatches.Patch(color=C_SIGNAL, label="Out-of-fold P(Alert), 60-min trailing mean"),
        Line2D([], [], color=C_ALERT, label=f"th$_{{op}}$ = {th:.2f} (A)"),
        mpatches.Patch(color=C_DET, label="Alert declared"),
        mpatches.Patch(color=C_ERUPT, alpha=0.4, label="Cataloged episode")],
        loc="upper left", ncol=4, fontsize=10, framealpha=0.9)
    save(fig, "FigS_2023_oof_alerts")


def figS_window(windows=(10, 20, 30)):
    print("Figura S (ventana del z-score)")
    cols = {10: "#E65100", 20: "#6A1B9A", 30: "#1565C0"}
    cat = catalog_2019()
    t0, t1 = pd.Timestamp("2019-06-10"), pd.Timestamp("2019-10-01")
    fig, axs = plt.subplots(2, 1, figsize=(16, 9), sharex=True, gridspec_kw={"hspace": 0.1})
    for d in windows:
        base = INT.parent / f"intermediate_W{d}"
        if not (base / "features_2019.parquet").exists():
            print(f"  falta {base}, se omite W={d}"); continue
        f = pd.read_parquet(base / "features_2019.parquet"); f["Time"] = pd.to_datetime(f["Time"])
        v = pd.read_parquet(base / "validation_2019.parquet"); v["Time"] = pd.to_datetime(v["Time"])
        f = f[(f["Time"] >= t0) & (f["Time"] <= t1)].set_index("Time")
        v = v[(v["Time"] >= t0) & (v["Time"] <= t1)].set_index("Time")
        th = json.load(open(base / "postprocess_report.json"))["th_op"]
        se = f["entropy_inst"].where(f["valid"] == 1).rolling("6h").mean()
        axs[0].plot(se.index, se.values, color=cols[d], lw=0.9, label=f"W = {d} days")
        pa = v["p_alert_sm"].where(v["valid"] == 1)
        axs[1].plot(pa.index, pa.values, color=cols[d], lw=0.5, alpha=0.85,
                    label=f"W = {d} days (th$_{{op}}$ = {th:.2f}, B)")
        axs[1].axhline(th, color=cols[d], lw=0.8, dashes=(6, 3))
    for ax in axs:
        add_event_shading(ax, cat, alpha=0.15)
        ax.tick_params(direction="out", length=8, labelsize=13)
    for i, (_, r) in enumerate(cat.iterrows()):
        axs[0].text(r["start"], 1.01 + 0.06 * (i % 3), r["id"], transform=axs[0].get_xaxis_transform(),
                    fontsize=10, ha="center")
    axs[0].axhline(0, color="gray", lw=0.8, alpha=0.65)
    axs[0].set_ylabel("Normalized SE (z)\n6-h trailing mean", fontsize=14)
    axs[1].set_ylabel("P(Alert)", fontsize=14); axs[1].set_ylim(0, 1.05)
    axs[0].legend(fontsize=11, loc="lower left", framealpha=0.9, ncol=3)
    axs[1].legend(fontsize=11, loc="upper left", framealpha=0.9, ncol=3)
    axs[1].set_xlim(t0, t1)
    axs[1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%d-%b")); axs[1].set_xlabel("Date (2019)", fontsize=13)
    add_panel_label(axs[0], "a)"); add_panel_label(axs[1], "b)")
    save(fig, "FigS_window_sensitivity")


if __name__ == "__main__":
    fig3()
    fig3(with_oof_panel=True)
    fig5()
    fig6()
    fig7()
    figS_2023()
    figS_window()
    print(f"\nListo. Figuras en {OUT}")
