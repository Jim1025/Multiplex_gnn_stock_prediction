"""
run_input_window_queue.py — 評估議題 3（改版）：輸入視窗長度的訓練佇列（第一折）

登記：docs/proposal_1209_revision.md §10 附錄（訓練前寫下）。模型、超參數、損失、早停都不動，只改輸入視窗的天數：

    MAGNET          主結果 SA 的指令 + --t-history T                       tag tw50_rgcnSAT{T}_s{S}    T = 2–5
    單市場消融      同上 + --disable-a12                                    tag tw50_smktSAT{T}_s{S}    T = 2–5
    MEIG [1]        主表 run 的 config_snapshot + --meig-input-steps T     tag tw50_bl_meigT{T}_s{S}   T = 1–5
                    （相關圖仍用 20 天窗估計，只把最後 T 天交給 GCN 與 LSTM）

T = 1 的 MAGNET 與單市場直接用既有的主結果（tw50_rgcnSA、tw50_smktSA）。種子都是 {42, 7, 123, 11, 99, 314, 555, 777, 888, 2026}。

階段：
    check   重現檢查：MAGNET s42 與單市場 s42 的 --t-history 1、MEIG s42 的 --meig-input-steps 20（tag …chk_s42）
    window  全部 130 個 run（MAGNET 40、單市場 40、MEIG 50）
    t1      備用：check 超出登記的容許範圍時，MAGNET 與單市場 T = 1 的全部種子在目前環境重訓（tag …T1_s{S}）

每個 run 只跑一次：已有 FINISHED 的同 tag run 就略過（佇列中斷後可直接重新執行本檔接續）；
非零結束碼或逾時只重跑一次。進度只印在終端機，不另存紀錄檔；run 失敗時印出它輸出的最後 40 行。
長時間執行時用 caffeinate 包起來，避免系統閒置睡眠（螢幕可以關）：

    caffeinate -i -m -s .venv/bin/python scripts/run_input_window_queue.py --stage window --workers 2
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")

MAGNET_CFG = "runs/tw50/beta/20260829_0629_tw50_betaF1nA2r1_s42/config_snapshot.yaml"
MAGNET_FLAGS = ["--tw-relational", "--tw-relational-placement", "replace_gat_l2",
                "--tw-relational-blocks", "4", "--tw-relational-relations", "same_industry"]
MEIG_CFG = "runs/tw50/baselines/20260814_1549_tw50_bl_meig_s42/config_snapshot.yaml"
SEEDS = [42, 7, 123, 11, 99, 314, 555, 777, 888, 2026]
WINDOWS_MAGNET = [2, 3, 4, 5]
WINDOWS_MEIG = [1, 2, 3, 4, 5]
TIMEOUT_S = 90 * 60        # 單一 run 的上限；平常 MAGNET 約 4–15 分鐘、MEIG 約 2–5 分鐘

_lock = threading.Lock()


def job(model: str, T: int, seed: int, name: str | None = None) -> dict:
    name = name or f"T{T}"
    base = [PY, "-m", "src.train.train", "--seed", str(seed)]
    if model == "magnet":
        tag = f"tw50_rgcnSA{name}_s{seed}"
        cmd = [*base, "--config", MAGNET_CFG, "--tag", tag, *MAGNET_FLAGS, "--t-history", str(T)]
    elif model == "single":
        tag = f"tw50_smktSA{name}_s{seed}"
        cmd = [*base, "--config", MAGNET_CFG, "--tag", tag, *MAGNET_FLAGS, "--disable-a12", "--t-history", str(T)]
    elif model == "meig":
        tag = f"tw50_bl_meig{name}_s{seed}"
        cmd = [*base, "--config", MEIG_CFG, "--tag", tag, "--meig-input-steps", str(T)]
    else:
        raise ValueError(model)
    return dict(model=model, T=T, seed=seed, tag=tag, cmd=cmd)


def jobs_for(stage: str) -> list[dict]:
    if stage == "check":
        return [job("magnet", 1, 42, "T1chk"), job("single", 1, 42, "T1chk"), job("meig", 20, 42, "T20chk")]
    if stage == "window":
        # 種子在外層：中途停下來時各個 T 的種子數相同
        out = []
        for s in SEEDS:
            out += [job("magnet", T, s) for T in WINDOWS_MAGNET]
            out += [job("single", T, s) for T in WINDOWS_MAGNET]
            out += [job("meig", T, s) for T in WINDOWS_MEIG]
        return out
    if stage == "t1":
        return [job(m, 1, s) for s in SEEDS for m in ("magnet", "single")]
    raise ValueError(stage)


def finished_run(tag: str) -> Path | None:
    """已有同 tag 且 status = FINISHED 的 run 目錄就回傳（取最新一個）。"""
    hits = []
    for d in (ROOT / "runs").rglob(f"*_{tag}"):
        m = d / "meta.json"
        if d.is_dir() and m.exists():
            try:
                meta = json.loads(m.read_text())
            except json.JSONDecodeError:
                continue
            if meta.get("tag") == tag and meta.get("status") == "FINISHED":
                hits.append(d)
    return sorted(hits)[-1] if hits else None


def record(**row) -> None:
    row["time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _lock:
        print(f"[{row['time']}] {row.get('tag', '')} {row.get('event', '')} "
              + " ".join(f"{k}={v}" for k, v in row.items() if k not in ("time", "tag", "event", "cmd")),
              flush=True)


def run_one(j: dict) -> None:
    tag = j["tag"]
    done = finished_run(tag)
    if done is not None:
        record(tag=tag, event="skip", reason="已有 FINISHED 的 run", run=str(done.relative_to(ROOT)))
        return
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    for attempt in (1, 2):
        record(tag=tag, event="start", attempt=attempt)
        t0 = time.time()
        with tempfile.TemporaryFile("w+", errors="replace") as f:      # 訓練輸出只暫存，結束就丟
            try:
                rc = subprocess.run(j["cmd"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                    timeout=TIMEOUT_S, env=env).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
            f.seek(0)
            tail = "".join(f.readlines()[-40:])
        mins = round((time.time() - t0) / 60, 1)
        done = finished_run(tag)
        if rc == 0 and done is not None:
            tm = json.loads((done / "meta.json").read_text()).get("test_metrics") or {}
            record(tag=tag, event="done", attempt=attempt, minutes=mins, run=str(done.relative_to(ROOT)),
                   IC=round(tm.get("IC", float("nan")), 4), RankIC=round(tm.get("RankIC", float("nan")), 4))
            return
        record(tag=tag, event="fail", attempt=attempt, minutes=mins, returncode=rc)
        with _lock:
            print(f"---- {tag} 輸出的最後 40 行 ----\n{tail}----", flush=True)
    record(tag=tag, event="give_up")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["check", "window", "t1"])
    ap.add_argument("--workers", type=int, default=2, help="並行的佇列數（預設 2）")
    ap.add_argument("--dry-run", action="store_true", help="只列出指令")
    args = ap.parse_args()

    jobs = jobs_for(args.stage)
    if args.dry_run:
        for j in jobs:
            print(("[已完成] " if finished_run(j["tag"]) else "") + " ".join(j["cmd"]))
        print(f"共 {len(jobs)} 個 run")
        return
    record(event="queue_start", stage=args.stage, n_jobs=len(jobs), workers=args.workers)
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)

    def worker() -> None:
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            run_one(j)

    threads = [threading.Thread(target=worker) for _ in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    record(event="queue_end", stage=args.stage)


if __name__ == "__main__":
    main()
