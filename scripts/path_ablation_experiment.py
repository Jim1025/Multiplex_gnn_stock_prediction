"""
path_ablation_experiment.py — FEC 三條路徑的消融，現行主結果模型（第一折，proposal_1209 §12）

    ĥ₁ⱼ = ① γⱼ·h̄₁ + ② αⱼ·h₁,p(j) + ③ Σᵢ Bᵢⱼ·(h₁ᵢ − h̄₁)          完整 = tw50_rgcnSA（不重訓）

        noF    關 ① 共同因子（P1）     --beta-ablate factor
        noA    關 ② ADR 項（P2）       --beta-ablate identity
        noR    關 ③ 殘差耦合（P3）     --beta-ablate residual
        onlyF  只留 ①                  --beta-ablate identity,residual

編號依簡報；程式碼註解與 proposal_819 §26 用舊編號（① ADR、② 因子），不要混用。
每個 arm 都重新訓練，其他設定不動。登記（判準、判讀）在 docs/proposal_1209_revision.md §12 附錄。

    caffeinate -i -m -s .venv/bin/python scripts/path_ablation_experiment.py train --workers 6
    .venv/bin/python scripts/path_ablation_experiment.py eval [--write]
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
from pathlib import Path

import numpy as np
from scipy import stats

import adr_demean_experiment as A
from adr_demean_experiment import L, Q, R, ROOT

MAIN, SINGLE, CHECK = "tw50_rgcnSA", "tw50_smktSA", "tw50_rgcnSApath0chk"
ARMS = {"noF": ("tw50_rgcnSApathnoF", "factor", "關 ① 共同因子"),
        "noA": ("tw50_rgcnSApathnoA", "identity", "關 ② ADR 項"),
        "noR": ("tw50_rgcnSApathnoR", "residual", "關 ③ 殘差耦合"),
        "onlyF": ("tw50_rgcnSApathonlyF", "identity,residual", "只留 ①")}
PRIMARY = ("noF", "noA", "noR")
FLAG = {"factor": "beta_use_factor", "identity": "beta_use_identity", "residual": "beta_use_residual"}
OUT_JSON = ROOT / "docs" / "figures" / "data" / "eval_path_ablation.json"


def train(workers: int) -> None:
    q: queue.Queue = queue.Queue()
    q.put(A.cmd(f"{CHECK}_s42", 42))
    for s in Q.SEEDS:                       # 種子在外層：中途停下時各 arm 的種子數相同
        for arm, ab, _ in ARMS.values():
            q.put(A.cmd(f"{arm}_s{s}", s, "--beta-ablate", ab))

    def work() -> None:
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            Q.run_one(j)

    ts = [threading.Thread(target=work) for _ in range(workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def evaluate(write: bool) -> None:
    bad = A.config_diff(CHECK, set())
    for arm, ab, _ in ARMS.values():
        keys = {("model", "weak_links", FLAG[x]) for x in ab.split(",")}
        bad += A.config_diff(arm, keys)
        for s, d in R.find_seeds(arm).items():
            wl = A.yaml.safe_load((Path(d) / "config_snapshot.yaml").read_text())["model"]["weak_links"]
            bad += [f"{arm}_s{s}: {k[-1]} 不是 false" for k in keys if wl.get(k[-1]) is not False]
    if bad:
        raise SystemExit("設定與登記不符：\n  " + "\n  ".join(bad))
    names = {MAIN: "完整 ①+②+③", **{a: zh for a, _, zh in ARMS.values()}, SINGLE: "單市場（參考）"}
    st = {a: R.neural_stats(a) for a in names}
    for a, x in st.items():
        if x["n"] != A.N_SEEDS or len(x["daily_ic"]) != A.N_DAYS:
            raise SystemExit(f"{a}: {x['n']} 顆、{len(x['daily_ic'])} 天，不完整")
    chk, ref = R.neural_stats(CHECK)["per_ic"]["42"], st[MAIN]["per_ic"]["42"]
    print(f"重現檢查 s42：{chk:+.4f}，原 run {ref:+.4f}，差 {chk - ref:+.4f}（容許 ±{A.CHECK_TOL}）")
    if abs(chk - ref) > A.CHECK_TOL:
        raise SystemExit("重現檢查超出容許範圍：依登記，先重訓完整模型 10 顆，不看消融的結果")

    paired = L.build_groups()["ADR-paired"]
    res = dict(fold=1, n_days=A.N_DAYS, check_s42=dict(new=chk, ref=ref), arms={}, tests={})
    S, tk = {}, None
    print("\n第一折 test（種子平均 ± 種子標準差）；分組是每檔的平均 IC 貢獻")
    for a, zh in names.items():
        parts = [L.contributions(f) for f in L.pred_files("neural", a)]
        tk = tk or parts[0][1]
        if any(p[1] != tk for p in parts):
            raise SystemExit(f"{a} 的股票順序不同")
        S[a] = {"IC": L.seed_mean(np.stack([p[2] for p in parts])),
                "RankIC": L.seed_mean(np.stack([p[3] for p in parts]))}
        idx = {"all": list(range(len(tk))), "paired": [i for i, t in enumerate(tk) if t in paired],
               "unpaired": [i for i, t in enumerate(tk) if t not in paired]}
        x = st[a]
        metas = [json.loads((Path(d) / "meta.json").read_text()) for d in R.find_seeds(a).values()]
        val = np.array([m["best_val_IC"] for m in metas])
        res["arms"][a] = dict(name=zh, ic=x["ic"], ic_sd=x["ic_sd"], ric=x["ric"], ric_sd=x["ric_sd"],
                              val_ic=float(val.mean()), val_ic_sd=float(val.std(ddof=1)),
                              ic_paired=float(np.nanmean(S[a]["IC"][:, idx["paired"]])),
                              ic_unpaired=float(np.nanmean(S[a]["IC"][:, idx["unpaired"]])),
                              per_ic={k: float(v) for k, v in x["per_ic"].items()})
        r = res["arms"][a]
        print(f"  {zh}：IC {r['ic']:+.4f} ± {r['ic_sd']:.4f}  RankIC {r['ric']:+.4f} ± {r['ric_sd']:.4f}  "
              f"配對 {r['ic_paired']:+.3f}  未配對 {r['ic_unpaired']:+.3f}  val {r['val_ic']:+.4f}")

    print("\n消融 − 完整（負 = 拿掉後變差）：逐日 HAC 雙尾；跨種子為同種子配對 t")
    for k, (a, _, zh) in ARMS.items():
        t = res["tests"][k] = {}
        for g, ii in idx.items():
            for m in ("IC", "RankIC"):
                d, se, p, _ = L.hac(S[a][m][:, ii].mean(1) - S[MAIN][m][:, ii].mean(1))
                t[f"{g}_{m}"] = dict(diff=d, se=se, p=p, ci95=[d - 1.96 * se, d + 1.96 * se])
        ds = np.array([st[a]["per_ic"][s] - st[MAIN]["per_ic"][s] for s in st[MAIN]["per_ic"]])
        t["seed"] = dict(p=float(stats.ttest_1samp(ds, 0).pvalue), n_lower=int((ds < 0).sum()))
    for key in ("all_IC", "seed"):
        for k, ph in zip(PRIMARY, L.holm([res["tests"][k][key]["p"] for k in PRIMARY])):
            res["tests"][k][key]["p_holm"] = float(ph)
    for k, (_, _, zh) in ARMS.items():
        t = res["tests"][k]
        print(f"  {zh}：" + "  ".join(f"{n} {t[n]['diff']:+.4f} [{t[n]['ci95'][0]:+.4f}, {t[n]['ci95'][1]:+.4f}] p {t[n]['p']:.4f}"
                                      for n in ("all_IC", "all_RankIC", "paired_IC", "unpaired_IC")))
        print(f"      逐日 Holm {t['all_IC'].get('p_holm', float('nan')):.4f}；跨種子 p {t['seed']['p']:.4f}"
              f"（Holm {t['seed'].get('p_holm', float('nan')):.4f}），較低 {t['seed']['n_lower']}/{A.N_SEEDS} 顆")
    if write:
        OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        print(f"\n寫入 {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "eval"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    train(a.workers) if a.stage == "train" else evaluate(a.write)
