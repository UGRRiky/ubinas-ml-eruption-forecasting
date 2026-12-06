"""
================================================================================
 reviewer_analyses.py  (Etapa 8, revisión Frontiers 2016550)
================================================================================
Análisis pedidos por los revisores 2 y 3. Requiere haber corrido antes las
etapas 1-7 del pipeline v2 (features con suavizado trailing y train.py que
guarda loso_oof_2023.parquet).

Salidas en intermediate/reviewer/:
  R1_thresholds_2023.json        umbrales calibrados SOLO con 2023 (out-of-fold)
  R2_2023_oof_metrics.json       matrices de confusión y métricas por clase 2023
  R3_2023_episode_anticipation.csv   anticipación de los 76 episodios 2023 por estación
  R4_2019_alert_intervals_<cfg>.csv  intervalos de alerta (activación/desactivación)
  R5_2019_episode_table_<cfg>.csv    por episodio: inicio, alerta asociada, lead, estado
  R6_preeruptive_auc.json        AUC Pre-eruptivo vs No-Alerta (sin minutos eruptivos)
  R7_event_type_exclusions.csv   episodios 2023 excluidos del clasificador exp/emi
  R8_entropy_only.json           SE sola: cruda vs z-score; RF solo-entropía vs completo
  summary.txt                    resumen legible para la carta de respuesta

<cfg> = "cal2023" (configuración A: umbrales congelados desde 2023, out-of-fold)
y "cal2019" (configuración B: umbrales recalibrados con la quietud de UBI4
antes de la crisis, 1-ene a 17-jun de 2019; no usa etiquetas eruptivas).
Uso:  python reviewer_analyses.py
================================================================================
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_recall_fscore_support

import config as C
import sustained as S

OUT = C.INTERMEDIATE / "reviewer"
OUT.mkdir(exist_ok=True)
TH_GRID = np.round(np.arange(0.05, 0.951, 0.005), 3)
LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


# ──────────────────────────────────────────────────────────────────────────
# utilidades
# ──────────────────────────────────────────────────────────────────────────
def trailing_mean(times, values, minutes=60):
    s = pd.Series(np.asarray(values, float), index=pd.to_datetime(times))
    return s.rolling(f"{minutes}min").mean().values


def intervals_for(times, p, th):
    dec = S.alert_density(times, p, th, persist_min=C.PERSIST_MIN,
                          density_frac=C.DENSITY_FRAC)
    return S.declaration_intervals(times, dec)


def zero_fa_threshold(series_by_station):
    """Umbral más bajo sin declaraciones sostenidas en quietud, exigido en
    TODAS las estaciones. series_by_station: {st: (times_quiet, p_quiet)}"""
    for th in TH_GRID:
        ok = True
        for st, (tq, pq) in series_by_station.items():
            if len(tq) == 0:
                continue
            dec = S.alert_density(tq, pq, th, persist_min=C.PERSIST_MIN,
                                  density_frac=C.DENSITY_FRAC)
            if dec.any():
                ok = False
                break
        if ok:
            return float(th)
    return None


def episode_table(times, p_sm, th, catalog, assoc_h=C.ASSOC_WINDOW_H):
    """Tabla por episodio con definición ESTRICTA de alerta fresca:
       fresh                    : la alerta asociada se activó después del FIN
                                  del episodio anterior (o no hay anterior)
       started_during_previous  : se activó durante el episodio anterior
       inherited                : se activó antes del INICIO del episodio anterior
    """
    ivs = intervals_for(times, p_sm, th)
    assoc = pd.to_timedelta(assoc_h, unit="h")
    rows, prev = [], None
    for ev in catalog:
        if ev.get("override") is not None:
            continue
        t0, t1 = pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"])
        cands = [iv for iv in ivs if iv[1] >= t0 - assoc and iv[0] <= t0]
        row = {"episode": ev["label"], "type": ev["type"], "onset": t0, "end": t1,
               "alert_on": None, "alert_off": None, "lead_h": None,
               "active_at_onset": False, "status": "not_anticipated"}
        if cands:
            on, off = min(cands, key=lambda x: x[0])
            row.update(alert_on=on, alert_off=off,
                       lead_h=round((t0 - on).total_seconds() / 3600, 1),
                       active_at_onset=bool(on <= t0 <= off))
            if prev is None or on > pd.Timestamp(prev["end"]):
                row["status"] = "fresh"
            elif on >= pd.Timestamp(prev["start"]):
                row["status"] = "started_during_previous"
            else:
                row["status"] = "inherited"
        rows.append(row)
        prev = ev
    return pd.DataFrame(rows), ivs


def unfollowed_alerts(ivs, catalog, horizon_h=C.ASSOC_WINDOW_H):
    """Intervalos de alerta que no fueron seguidos por el inicio de un
    episodio entre su activación y su fin + horizon_h."""
    onsets = [pd.Timestamp(e["start"]) for e in catalog if e.get("override") is None]
    out = []
    for on, off in ivs:
        lim = off + pd.to_timedelta(horizon_h, unit="h")
        if not any(on <= o <= lim for o in onsets):
            out.append((on, off))
    return out


def safe_auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    m = ~np.isnan(s)
    if len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], s[m]))


# ──────────────────────────────────────────────────────────────────────────
# 1) Umbrales 2023 out-of-fold
# ──────────────────────────────────────────────────────────────────────────
def thresholds_2023(oof):
    log("\n[R1] Umbrales calibrados exclusivamente con 2023 (predicciones LOSO out-of-fold)")
    q_alert, q_unrest, pooled_unrest = {}, {}, []
    oof = oof.sort_values(["station", "Time"]).copy()
    oof["p_alert_sm"] = np.nan
    oof["p_unrest_sm"] = np.nan
    for st, g in oof.groupby("station"):
        idx = g.index
        oof.loc[idx, "p_alert_sm"] = trailing_mean(g["Time"], g["p_alert"])
        oof.loc[idx, "p_unrest_sm"] = trailing_mean(g["Time"], 1 - g["p_c0"])
        gq = oof.loc[idx][oof.loc[idx, "state_4c"] == C.STATE_QUIET]
        q_alert[st] = (gq["Time"].values, gq["p_alert_sm"].values)
        pooled_unrest.append(gq["p_unrest_sm"].values)
    th_op = zero_fa_threshold(q_alert)
    th_unrest = float(np.nanpercentile(np.concatenate(pooled_unrest), 99.5))
    # el umbral de unrest también debe cumplir cero declaraciones en quietud 2023
    for st, g in oof.groupby("station"):
        gq = g[g["state_4c"] == C.STATE_QUIET]
        n = len(intervals_for(gq["Time"].values, gq["p_unrest_sm"].values, th_unrest))
        log(f"    {st}: declaraciones de unrest falsas en quietud 2023 con P99.5 = {n}")
    res = {"th_op_2023": th_op, "th_unrest_2023": th_unrest,
           "quiescent_2023": "state_4c == 0 (1 ene - 16 may 2023)",
           "criterion_th_op": "lowest threshold with zero sustained declarations "
                              "(85%/6 h) in the 2023 quiescent interval at all three stations",
           "criterion_th_unrest": "99.5th percentile of out-of-fold P(>=Unrest), "
                                  "2023 quiescent interval, three stations pooled"}
    json.dump(res, open(OUT / "R1_thresholds_2023.json", "w"), indent=2)
    log(f"    th_op_2023 = {th_op}   th_unrest_2023 = {th_unrest:.4f}")
    return res, oof


# ──────────────────────────────────────────────────────────────────────────
# 2) Métricas 2023 out-of-fold (matrices de confusión de entrenamiento)
# ──────────────────────────────────────────────────────────────────────────
def metrics_2023(oof, th_op):
    log("\n[R2] Rendimiento 2023 out-of-fold (cada estación predicha por un modelo que no la vio)")
    res = {}
    for st, g in list(oof.groupby("station")) + [("ALL", oof)]:
        yb = g["label_bin_op"].values
        pb = (g["p_alert"].values >= th_op).astype(int)
        cmb = confusion_matrix(yb, pb, labels=[0, 1])
        pc = g[[f"p_c{k}" for k in range(4)]].values
        y4 = g["state_4c"].values
        p4 = np.nanargmax(np.nan_to_num(pc, nan=-1), axis=1)
        cm4 = confusion_matrix(y4, p4, labels=[0, 1, 2, 3])
        pr, rc, f1, n = precision_recall_fscore_support(y4, p4, labels=[0, 1, 2, 3], zero_division=0)
        res[st] = {"auc_binary": safe_auc(yb, g["p_alert"]),
                   "cm_binary_rows_true_cols_pred": cmb.tolist(),
                   "cm_4class_rows_true_cols_pred": cm4.tolist(),
                   "per_class": {C.STATE_NAMES[k]: {"precision": round(float(pr[k]), 3),
                                                    "recall": round(float(rc[k]), 3),
                                                    "f1": round(float(f1[k]), 3),
                                                    "n": int(n[k])} for k in range(4)}}
        log(f"    {st}: AUC={res[st]['auc_binary']:.3f}  recall Pre={rc[2]:.2f}  recall Erup={rc[3]:.2f}")
    json.dump(res, open(OUT / "R2_2023_oof_metrics.json", "w"), indent=2, default=str)
    return res


def anticipation_2023(oof, th_op):
    log("\n[R3] Anticipación operacional de los episodios 2023 (out-of-fold, umbral 2023)")
    cat = C.load_catalog_2023()
    frames = []
    for st, g in oof.groupby("station"):
        tab, ivs = episode_table(g["Time"].values, g["p_alert_sm"].values, th_op, cat)
        tab.insert(0, "station", st)
        frames.append(tab)
        nf = (tab["status"] == "fresh").sum()
        nany = tab["lead_h"].notna().sum()
        unf = unfollowed_alerts(ivs, cat)
        log(f"    {st}: {nany}/{len(tab)} episodios con alerta activa en las 24 h previas "
            f"({nf} frescas); alertas no seguidas de episodio: {len(unf)}")
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT / "R3_2023_episode_anticipation.csv", index=False)
    return out


# ──────────────────────────────────────────────────────────────────────────
# 3) 2019: tablas de intervalos y episodios con ambas configuraciones
# ──────────────────────────────────────────────────────────────────────────
def analysis_2019(val, th_cfgs):
    log("\n[R4/R5] 2019 — intervalos de alerta y tabla por episodio")
    m = val["valid"] == 1
    t = val.loc[m, "Time"].values
    p = val.loc[m, "p_alert_sm"].fillna(0).values
    pu = val.loc[m, "p_unrest_sm"].fillna(0).values
    quiet = (val.loc[m, "Time"] < pd.Timestamp(C.QUIET_PURE_END)).values
    summary = {}
    for name, (th_op, th_un) in th_cfgs.items():
        tab, ivs = episode_table(t, p, th_op, C.CATALOG_2019)
        pd.DataFrame(ivs, columns=["alert_on", "alert_off"]).to_csv(
            OUT / f"R4_2019_alert_intervals_{name}.csv", index=False)
        tab.to_csv(OUT / f"R5_2019_episode_table_{name}.csv", index=False)
        fa_q = len(intervals_for(t[quiet], p[quiet], th_op))
        unf = unfollowed_alerts(ivs, C.CATALOG_2019)
        ivu = intervals_for(t, pu, th_un)
        first_un = next((on for on, off in ivu if on >= pd.Timestamp(C.QUIET_PURE_END)), None)
        fa_un = len(intervals_for(t[quiet], pu[quiet], th_un))
        leads = tab.loc[tab["status"] == "fresh", "lead_h"].dropna()
        summary[name] = {"th_op": th_op, "th_unrest": th_un,
                         "anticipated_any": int(tab["lead_h"].notna().sum()),
                         "fresh": int((tab["status"] == "fresh").sum()),
                         "started_during_previous": int((tab["status"] == "started_during_previous").sum()),
                         "inherited": int((tab["status"] == "inherited").sum()),
                         "fresh_lead_range_h": [float(leads.min()), float(leads.max())] if len(leads) else None,
                         "fresh_lead_median_h": float(leads.median()) if len(leads) else None,
                         "false_alert_declarations_quiescence": fa_q,
                         "alert_intervals_total": len(ivs),
                         "alert_intervals_not_followed_by_episode": len(unf),
                         "unrest_declared": str(first_un),
                         "false_unrest_declarations_quiescence": fa_un}
        log(f"\n  Configuración {name}: th_op={th_op}  th_unrest={th_un:.4f}")
        log(tab[["episode", "onset", "alert_on", "alert_off", "lead_h", "status"]].to_string(index=False))
        log(f"    falsas declaraciones en quietud: {fa_q}; alertas no seguidas de episodio: "
            f"{len(unf)} de {len(ivs)}; unrest declarado: {first_un}")
    json.dump(summary, open(OUT / "R5_2019_summary.json", "w"), indent=2, default=str)
    return summary


# ──────────────────────────────────────────────────────────────────────────
# 4) Pre-eruptivo vs No-Alerta (Revisor 3, comentario 4)
# ──────────────────────────────────────────────────────────────────────────
def preeruptive_auc(val, oof):
    log("\n[R6] AUC por subproblema (excluyendo la otra clase de Alerta)")
    res = {}
    for name, df, s in [("2019_UBI4", val[val["valid"] == 1], "p_alert"),
                        ("2023_OOF_all", oof, "p_alert")]:
        st = df["ref_4class"] if "ref_4class" in df else df["state_4c"]
        st = st.values
        sc = df[s].values
        mpre = np.isin(st, [0, 1, 2]); mer = np.isin(st, [0, 1, 3])
        res[name] = {"pre_vs_noalert": safe_auc(st[mpre] == 2, sc[mpre]),
                     "eruptive_vs_noalert": safe_auc(st[mer] == 3, sc[mer]),
                     "pre_vs_unrest_only": safe_auc(st[np.isin(st, [1, 2])] == 2,
                                                    sc[np.isin(st, [1, 2])])}
        log(f"    {name}: Pre vs No-Alert={res[name]['pre_vs_noalert']:.3f}  "
            f"Erup vs No-Alert={res[name]['eruptive_vs_noalert']:.3f}  "
            f"Pre vs Unrest={res[name]['pre_vs_unrest_only']:.3f}")
    json.dump(res, open(OUT / "R6_preeruptive_auc.json", "w"), indent=2)
    return res


# ──────────────────────────────────────────────────────────────────────────
# 5) Episodios excluidos del clasificador explosión/emisión (Revisor 3, 6)
# ──────────────────────────────────────────────────────────────────────────
def event_type_exclusions(oof, th_op_2023, th_op_v1):
    """v1: P(Alert) in-sample SIN suavizar y th_op de 2019 (lo que hizo event_type.py).
       v2: P(Alert) out-of-fold suavizada y th_op_2023 (propuesto)."""
    import joblib
    log("\n[R7] Episodios 2023 sin alerta (excluidos del clasificador exp/emi)")
    cat = C.load_catalog_2023()
    feat23 = pd.read_parquet(C.INTERMEDIATE / "features_2023.parquet")
    feat23["Time"] = pd.to_datetime(feat23["Time"])
    mb = joblib.load(C.INTERMEDIATE / "model_binary.joblib")
    rf, sel = mb["model"], mb["features"]
    ins = {}
    for st, g in feat23.groupby("station"):
        g = g.sort_values("Time")
        pp = rf.predict_proba(g[sel].fillna(0))[:, 1]
        pp[g["valid"].values != 1] = np.nan
        ins[st] = (g["Time"].values, pp)
    oofd = {st: (g["Time"].values, g["p_alert_sm"].values) for st, g in oof.groupby("station")}
    rows = []
    assoc = pd.to_timedelta(C.ASSOC_WINDOW_H, unit="h")
    for ev in cat:
        t0 = pd.Timestamp(ev["start"])
        r = {"episode": ev["label"], "type": ev["type"], "onset": t0}
        for tag, dct, th in [("v1_insample_th2019", ins, th_op_v1),
                             ("v2_oof_th2023", oofd, th_op_2023)]:
            hit = False
            for st, (tt, pp) in dct.items():
                ivs = intervals_for(tt, np.nan_to_num(pp, nan=0), th)
                if any(iv[1] >= t0 - assoc and iv[0] <= t0 for iv in ivs):
                    hit = True
                    break
            r[tag] = "alert" if hit else "NO alert (excluded)"
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "R7_event_type_exclusions.csv", index=False)
    for tag in ["v1_insample_th2019", "v2_oof_th2023"]:
        ex = df[df[tag].str.startswith("NO")]
        log(f"    {tag}: {len(ex)} excluidos -> " +
            "; ".join(f"{a} ({b}, {c:%d-%b %H:%M})" for a, b, c in
                      zip(ex["episode"], ex["type"], ex["onset"])))
    return df


# ──────────────────────────────────────────────────────────────────────────
# 6) Entropía sola: cruda vs z-score, y RF solo-entropía (Revisor 3, 5)
# ──────────────────────────────────────────────────────────────────────────
def entropy_only():
    log("\n[R8] Entropía de Shannon sola")
    lab23 = pd.read_parquet(C.INTERMEDIATE / "stations_2023_labeled.parquet")
    feat23 = pd.read_parquet(C.INTERMEDIATE / "features_2023.parquet")
    lab19 = pd.read_parquet(C.INTERMEDIATE / "ub4_2019_labeled.parquet")
    feat19 = pd.read_parquet(C.INTERMEDIATE / "features_2019.parquet")
    for d in (lab23, feat23, lab19, feat19):
        d["Time"] = pd.to_datetime(d["Time"])
    res = {}
    # (a) escalar: SE cruda (media trailing 60 min) vs SE z (entropy_inst)
    raw23 = []
    for st, g in lab23.groupby("station"):
        g = g.sort_values("Time")
        raw23.append(pd.DataFrame({"Time": g["Time"].values, "station": st,
                                   "se_raw": trailing_mean(g["Time"], g["entropy_val"])}))
    raw23 = pd.concat(raw23)
    m23 = feat23[["Time", "station", "entropy_inst", "label_bin_op", "valid"]].merge(
        raw23, on=["Time", "station"], how="left")
    m23 = m23[m23["valid"] == 1]
    g19 = lab19.sort_values("Time")
    raw19 = pd.DataFrame({"Time": g19["Time"].values,
                          "se_raw": trailing_mean(g19["Time"], g19["entropy_val"])})
    m19 = feat19[["Time", "entropy_inst", "label_bin_op", "valid"]].merge(raw19, on="Time", how="left")
    m19 = m19[(m19["valid"] == 1) & (m19["Time"].dt.year == 2019)]
    for col in ["se_raw", "entropy_inst"]:
        a23 = safe_auc(m23["label_bin_op"], m23[col])
        sign = 1 if a23 >= 0.5 else -1   # dirección fijada con 2023
        res[f"scalar_{col}"] = {
            "auc_2023_pooled_3stations": safe_auc(m23["label_bin_op"], sign * m23[col]),
            "auc_2023_per_station": {st: safe_auc(g["label_bin_op"], sign * g[col])
                                     for st, g in m23.groupby("station")},
            "auc_2019_UBI4": safe_auc(m19["label_bin_op"], sign * m19[col]),
            "direction": "higher=alert" if sign == 1 else "lower=alert"}
        log(f"    escalar {col}: AUC 2023 (3 est. juntas)={res[f'scalar_{col}']['auc_2023_pooled_3stations']:.3f}  "
            f"AUC 2019={res[f'scalar_{col}']['auc_2019_UBI4']:.3f}")
    # (b) RF solo con features derivadas de entropía (z), LOSO + 2019
    ecols = [c for c in feat23.columns if c.startswith("entropy_")]
    f23 = feat23[feat23["valid"] == 1]
    aucs = {}
    for st in f23["station"].unique():
        tr, te = f23[f23["station"] != st], f23[f23["station"] == st]
        rng = np.random.default_rng(0)
        neg = tr.index[tr["label_bin_op"] == 0]
        keep = np.concatenate([tr.index[tr["label_bin_op"] == 1].values,
                               rng.choice(neg, len(neg) // C.SUBSAMPLE_MAJORITY, replace=False)])
        tr = tr.loc[np.sort(keep)]
        rf = RandomForestClassifier(n_estimators=C.N_TREES, min_samples_leaf=C.MIN_LEAF,
                                    n_jobs=-1, random_state=0, class_weight="balanced")
        rf.fit(tr[ecols].fillna(0), tr["label_bin_op"])
        aucs[st] = safe_auc(te["label_bin_op"], rf.predict_proba(te[ecols].fillna(0))[:, 1])
    rf.fit(f23[ecols].fillna(0), f23["label_bin_op"])   # modelo final solo-entropía
    f19 = feat19[(feat19["valid"] == 1) & (feat19["Time"].dt.year == 2019)]
    res["rf_entropy_only"] = {"n_features": len(ecols), "loso_auc": aucs,
                              "loso_auc_mean": float(np.mean(list(aucs.values()))),
                              "auc_2019": safe_auc(f19["label_bin_op"],
                                                   rf.predict_proba(f19[ecols].fillna(0))[:, 1])}
    log(f"    RF solo-entropía: LOSO medio={res['rf_entropy_only']['loso_auc_mean']:.3f}  "
        f"2019={res['rf_entropy_only']['auc_2019']:.3f}")
    json.dump(res, open(OUT / "R8_entropy_only.json", "w"), indent=2)
    return res


# ──────────────────────────────────────────────────────────────────────────
def run():
    log("=" * 70)
    log("ETAPA 8 — ANÁLISIS PARA LA RESPUESTA A LOS REVISORES")
    log("=" * 70)
    oof = pd.read_parquet(C.INTERMEDIATE / "loso_oof_2023.parquet")
    oof["Time"] = pd.to_datetime(oof["Time"])
    val = pd.read_parquet(C.INTERMEDIATE / "validation_2019.parquet")
    val["Time"] = pd.to_datetime(val["Time"])
    rep = json.load(open(C.INTERMEDIATE / "postprocess_report.json"))

    thr, oof = thresholds_2023(oof)
    metrics_2023(oof, thr["th_op_2023"])
    anticipation_2023(oof, thr["th_op_2023"])

    # configuración v1 (calibrada en 2019) recalculada aquí para que ambas
    # usen exactamente las mismas series
    m = val["valid"] == 1
    quiet = val.loc[m, "Time"] < pd.Timestamp(C.QUIET_PURE_END)
    th_un_2019 = float(np.percentile(val.loc[m, "p_unrest_sm"].fillna(0)[quiet], 99.5))
    cfgs = {"cal2019": (float(rep["th_op"]), th_un_2019),
            "cal2023": (thr["th_op_2023"], thr["th_unrest_2023"])}
    analysis_2019(val, cfgs)
    preeruptive_auc(val, oof)
    event_type_exclusions(oof, thr["th_op_2023"], float(rep["th_op"]))
    entropy_only()
    (OUT / "summary.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\nResultados en {OUT}")


if __name__ == "__main__":
    run()
