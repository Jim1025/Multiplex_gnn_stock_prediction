"""
adr_demean_experiment.py — ADR 項扣掉 h̄₁ 的對照（第一折，proposal_1209 §11）

    原式（MAGNET，tw50_rgcnSA）   ĥ₁ⱼ = γⱼ·h̄₁ + αⱼ·h₁,p(j)          + Σᵢ Bᵢⱼ·(h₁ᵢ − h̄₁)
    對照                          ĥ₁ⱼ = γⱼ·h̄₁ + αⱼ·(h₁,p(j) − h̄₁)  + Σᵢ Bᵢⱼ·(h₁ᵢ − h̄₁)
        P 直接替換（tw50_rgcnSAadrdmP）  只改式子，初始值照舊
        M 對齊起點（tw50_rgcnSAadrdmM）  另把配對股的 γ 初始值加上 α，第 0 步與原式是同一個模型

編號依簡報：① γⱼ·h̄₁、② ADR 項、③ 殘差項。超參數、損失、早停、種子、圖都不動。
登記（判準、判讀）在 docs/proposal_1209_revision.md §11 附錄，訓練前寫下。

    check   程式沒有改到原式：以目前程式重評主結果 10 顆的 best.pt，與存下的 val 預測比較
    train   21 個 run：P、M 各 10 顆，加上重現檢查 1 個（原式 s42，tag tw50_rgcnSAadr0chk_s42）
    eval    照登記彙整；--write 寫 docs/figures/data/eval_adr_demean.json

用法：
    .venv/bin/python scripts/adr_demean_experiment.py check
    caffeinate -i -m -s .venv/bin/python scripts/adr_demean_experiment.py train --workers 6
    .venv/bin/python scripts/adr_demean_experiment.py eval [--write]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import warnings
from pathlib import Path

import numpy as np
import yaml

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import results_table as R  # noqa: E402
import run_input_window_queue as Q  # noqa: E402
import stock_linkage_eval as L  # noqa: E402

MAIN, CHECK = "tw50_rgcnSA", "tw50_rgcnSAadr0chk"
ARMS = {"P": ("tw50_rgcnSAadrdmP", "plain", "直接替換"), "M": ("tw50_rgcnSAadrdmM", "matched", "對齊起點")}
_WL = ("model", "weak_links")
KEYS = {"P": {(*_WL, "beta_identity_demean")},
        "M": {(*_WL, "beta_identity_demean"), (*_WL, "beta_demean_matched_init")}}
CHECK_TOL = 0.0078            # 2 倍種子標準差，與 §10 的重現檢查相同
N_SEEDS, N_DAYS = 10, 246
OUT_JSON = ROOT / "docs" / "figures" / "data" / "eval_adr_demean.json"


def cmd(tag: str, seed: int, *extra: str) -> dict:
    return dict(tag=tag, seed=seed, cmd=[Q.PY, "-m", "src.train.train", "--config", Q.MAGNET_CFG,
                                         "--seed", str(seed), "--tag", tag, *Q.MAGNET_FLAGS, *extra])


def train(workers: int) -> None:
    jobs = [cmd(f"{CHECK}_s42", 42)] + [cmd(f"{arm}_s{s}", s, "--beta-identity-demean", mode)
                                         for s in Q.SEEDS for arm, mode, _ in ARMS.values()]
    lock = threading.Lock()

    def work() -> None:
        while True:
            with lock:
                if not jobs:
                    return
                j = jobs.pop(0)
            Q.run_one(j)

    ts = [threading.Thread(target=work) for _ in range(workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def check() -> None:
    import pandas as pd
    import torch
    import coupling_geometry as CG
    worst = 0.0
    for s, d in R.find_seeds(MAIN).items():
        m, cfg, p = CG.make_model(Path(d))
        with torch.no_grad():
            y = torch.cat([m(b)[0] for b in CG.make_loader(cfg, p, "val")]).numpy()
        df = pd.read_csv(Path(d) / "predictions" / "val_predictions.csv", dtype={"ticker": str})
        ref = df.pivot(index="target_date", columns="ticker", values="y_hat").sort_index()
        codes = list(m.universe.tw_nodes) if hasattr(m, "universe") else list(dict.fromkeys(df["ticker"]))
        worst = max(worst, float(np.abs(y - ref[codes].to_numpy()).max()))
    print(f"原式 10 顆：目前程式重評 val 與存下的預測，最大差 {worst:.2e}")


def flat(d: dict, pre: tuple = ()) -> dict:
    out = {}
    for k, v in d.items():
        out.update(flat(v, (*pre, k)) if isinstance(v, dict) else {(*pre, k): v})
    return out


def config_diff(arm: str, allowed: set) -> list[str]:
    """每顆種子的 config_snapshot 與主結果同種子比，回傳登記以外的差異。"""
    main, bad = R.find_seeds(MAIN), []
    for s, d in R.find_seeds(arm).items():
        a, b = (flat(yaml.safe_load((Path(x) / "config_snapshot.yaml").read_text())) for x in (main[s], d))
        bad += [f"{arm}_s{s}: {'.'.join(k)}" for k in a.keys() | b.keys()
                if a.get(k) != b.get(k) and k not in allowed]
    return bad


def coefficients(arm: str, demean: bool) -> dict:
    """配對股的 α、總市場暴露（原式 γ + α；對照 γ），與未配對股的 γ：[種子, 檔]。"""
    import torch
    from src.dataset.config import load_universe
    pair = np.array([i >= 0 for i in load_universe("tw50").pair_index])
    al, mk, gu = [], [], []
    for _, d in sorted(R.find_seeds(arm).items(), key=lambda kv: int(kv[0])):
        sd = torch.load(Path(d) / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
        sd = sd.get("model_state_dict", sd)
        a, g = sd["beta_alpha"].numpy().ravel(), sd["beta_gamma"].numpy().ravel()
        al.append(a[pair]); gu.append(g[~pair]); mk.append(g[pair] if demean else (g + a)[pair])
    return {"alpha_paired": np.array(al), "market_paired": np.array(mk), "gamma_unpaired": np.array(gu)}


def cross_seed_r(X: np.ndarray) -> float:
    C = np.corrcoef(X)
    return float(C[np.triu_indices(len(C), 1)].mean())


def evaluate(write: bool) -> None:
    bad = config_diff(CHECK, set())
    for k, (arm, _, _) in ARMS.items():
        bad += config_diff(arm, KEYS[k])
    if bad:
        raise SystemExit("設定與登記不符：\n  " + "\n  ".join(bad))
    chk, st = R.neural_stats(CHECK), {MAIN: R.neural_stats(MAIN)}
    ref = st[MAIN]
    d_chk = chk["per_ic"]["42"] - ref["per_ic"]["42"]
    print(f"重現檢查 s42：{chk['per_ic']['42']:+.4f}，原 run {ref['per_ic']['42']:+.4f}，差 {d_chk:+.4f}"
          f"（容許 ±{CHECK_TOL}）-> {'通過' if abs(d_chk) <= CHECK_TOL else '超出'}")
    if abs(d_chk) > CHECK_TOL:
        raise SystemExit("重現檢查超出容許範圍：依登記，先在目前環境重訓原式 10 顆，不看對照的結果")

    st |= {arm: R.neural_stats(arm) for arm, _, _ in ARMS.values()}
    for a, x in st.items():
        if x["n"] != N_SEEDS or len(x["daily_ic"]) != N_DAYS:
            raise SystemExit(f"{a}: {x['n']} 顆、{len(x['daily_ic'])} 天，不完整")
    labels = {MAIN: "原式", **{arm: f"{k} {zh}" for k, (arm, _, zh) in ARMS.items()}}
    res = dict(fold=1, n_days=N_DAYS, check_s42=dict(new=chk["per_ic"]["42"], ref=ref["per_ic"]["42"]), arms={}, tests={})
    print("\n第一折 test（種子平均 ± 種子標準差）")
    for arm, lab in labels.items():
        x = st[arm]
        metas = [json.loads((Path(d) / "meta.json").read_text()) for d in R.find_seeds(arm).values()]
        val = np.array([m["best_val_IC"] for m in metas])
        res["arms"][arm] = dict(ic=x["ic"], ic_sd=x["ic_sd"], ric=x["ric"], ric_sd=x["ric_sd"],
                                val_ic=float(val.mean()), val_ic_sd=float(val.std(ddof=1)),
                                best_epoch=float(np.mean([m["best_epoch"] for m in metas])),
                                per_ic={k: float(v) for k, v in x["per_ic"].items()})
        print(f"  {lab:10s} IC {x['ic']:+.4f} ± {x['ic_sd']:.4f}   RankIC {x['ric']:+.4f} ± {x['ric_sd']:.4f}   "
              f"val IC {val.mean():+.4f} ± {val.std(ddof=1):.4f}   最佳 epoch 平均 {res['arms'][arm]['best_epoch']:.0f}")

    paired = L.build_groups()["ADR-paired"]
    S = {}
    for arm in labels:
        parts = [L.contributions(f) for f in L.pred_files("neural", arm)]
        S[arm] = (parts[0][1], L.seed_mean(np.stack([p[2] for p in parts])), L.seed_mean(np.stack([p[3] for p in parts])))
    tk = S[MAIN][0]
    if any(S[a][0] != tk for a in S):
        raise SystemExit("各 arm 的股票順序不同")
    idx = {"all": list(range(len(tk))), "paired": [i for i, t in enumerate(tk) if t in paired],
           "unpaired": [i for i, t in enumerate(tk) if t not in paired]}
    pairs = [("P", ARMS["P"][0], MAIN), ("M", ARMS["M"][0], MAIN), ("M-P", ARMS["M"][0], ARMS["P"][0])]
    for lab, x, y in pairs:
        print(f"\n{lab}：{labels[x]} − {labels[y]}（逐日，HAC 雙尾）")
        for g, ii in idx.items():
            for k, name in ((1, "IC"), (2, "RankIC")):
                a, b = S[y][k][:, ii].mean(1), S[x][k][:, ii].mean(1)
                m, se, p, _ = L.hac(b - a)
                res["tests"][f"{lab}_{g}_{name}"] = dict(base=float(np.nanmean(a)), new=float(np.nanmean(b)), diff=m,
                                                         se=se, p=p, ci95=[m - 1.96 * se, m + 1.96 * se])
                print(f"  {g:9s}{name:7s} {np.nanmean(a):+.4f} -> {np.nanmean(b):+.4f}   差 {m:+.4f}"
                      f"（95% CI {m - 1.96 * se:+.4f} ~ {m + 1.96 * se:+.4f}，p {p:.4f}）")
        up = sum(st[x]["per_ic"][s] > st[y]["per_ic"][s] for s in ref["per_ic"])
        res["tests"][f"{lab}_seeds_higher"] = int(up)
        print(f"  同種子比較，前者較高：{up} / {N_SEEDS} 顆")
    for lab, ph in zip(("P", "M"), L.holm([res["tests"][f"{k}_all_IC"]["p"] for k in ("P", "M")])):
        res["tests"][f"{lab}_all_IC"]["p_holm"] = ph
        print(f"主要檢定 {lab} − 原式：IC 差 {res['tests'][f'{lab}_all_IC']['diff']:+.4f}，Holm p {ph:.4f}")

    print("\n係數（描述）：跨種子兩兩相關的平均、跨種子標準差的平均")
    for arm in labels:
        for k, X in coefficients(arm, arm != MAIN).items():
            r, sd = cross_seed_r(X), float(X.std(0, ddof=1).mean())
            res["arms"][arm][k] = dict(cross_seed_r=r, seed_sd=sd, mean=X.mean(0).tolist())
            print(f"  {labels[arm]:10s} {k:15s} r {r:+.3f}   sd {sd:.3f}   平均 {X.mean():+.3f}")
    if write:
        OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        print(f"\n寫入 {OUT_JSON.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "train", "eval"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    {"check": check, "train": lambda: train(a.workers), "eval": lambda: evaluate(a.write)}[a.stage]()


if __name__ == "__main__":
    main()
