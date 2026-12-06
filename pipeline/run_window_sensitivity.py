"""
run_window_sensitivity.py  (revisión Frontiers 2016550, Revisor 3 comentario 5)

Repite las etapas 3-8 con ventanas de referencia del z-score de 10, 20 y 30
días, manteniendo idénticos los splits, la selección de features y las reglas
operacionales. Cada ventana escribe en intermediate_W<d>/ para no pisar la
corrida principal. Requiere que las etapas 1-2 (load, label) ya se hayan
corrido en intermediate/.

Uso:   python run_window_sensitivity.py            (10, 20 y 30 días)
       python run_window_sensitivity.py 10         (una sola ventana)
Cada ventana se ejecuta en un proceso aparte para que los valores por
defecto de features.py tomen la ventana nueva.
"""
import json
import shutil
import subprocess
import sys

CHILD = r'''
import sys, shutil
import config as C
d = int(sys.argv[1])
C.W_ROLLING_DAYS = d
C.W_ROLLING_MIN = d * 1440
src = C.INTERMEDIATE
C.INTERMEDIATE = src.parent / f"intermediate_W{d}"
C.INTERMEDIATE.mkdir(exist_ok=True)
for f in ["stations_2023.parquet", "stations_2023_labeled.parquet",
          "ub4_2019.parquet", "ub4_2019_labeled.parquet"]:
    shutil.copy(src / f, C.INTERMEDIATE / f)
C.SKIP_FIG_EXPORT = True
import features, train, validate, postprocess, reviewer_analyses   # importa DESPUÉS de fijar W
for mod in (features, train, validate, postprocess, reviewer_analyses):
    mod.run()
'''


def main():
    windows = [int(a) for a in sys.argv[1:]] or [10, 20, 30]
    for d in windows:
        print(f"\n{'#'*70}\n# Ventana z-score = {d} días\n{'#'*70}")
        r = subprocess.run([sys.executable, "-c", CHILD, str(d)])
        if r.returncode != 0:
            print(f"  Falló la ventana {d} d"); return 1
    # tabla comparativa
    import config as C
    rows = []
    for d in windows:
        base = C.INTERMEDIATE.parent / f"intermediate_W{d}"
        loso = json.load(open(base / "loso_results.json"))
        rv = base / "reviewer"
        s19 = json.load(open(rv / "R5_2019_summary.json"))
        pre = json.load(open(rv / "R6_preeruptive_auc.json"))
        for cfg in ["cal2019", "cal2023"]:
            s = s19[cfg]
            rows.append({"W_days": d, "cfg": cfg,
                         "loso_auc_mean": round(sum(v["auc"] for v in loso.values()) / len(loso), 3),
                         "pre_vs_noalert_2019": round(pre["2019_UBI4"]["pre_vs_noalert"], 3),
                         "th_op": s["th_op"], "anticipated": s["anticipated_any"],
                         "fresh": s["fresh"], "fresh_lead_range_h": s["fresh_lead_range_h"],
                         "alerts_not_followed": s["alert_intervals_not_followed_by_episode"],
                         "false_quiescence": s["false_alert_declarations_quiescence"]})
    import pandas as pd
    df = pd.DataFrame(rows)
    out = C.INTERMEDIATE.parent / "window_sensitivity_summary.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nGuardado: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
