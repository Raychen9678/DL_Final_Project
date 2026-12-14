"""
彙整全組實驗結果：把每個人從 Kaggle 下載的 exp_XX.json 放進 results/，執行

    python src/collect_results.py

產生 results/summary.md（依變因分組、和 BASE 比較的差值、5 折中贏 BASE 幾折），也印在畫面上。
本機的表格模型結果（reports/cv_tabular.csv，E1、E2）若存在會一起列入。

特殊情況（自動處理，重跑不會洗掉註解）：
- 組員在別的環境重跑了 BASE（例如 D 在本機）→ 該組員的實驗跟他自己的 BASE 比，見 OWN_BASE
- E3 Stacking 沒有 exp_E3.json → 從 results/E/fusion_results.csv 讀整體 OOF
"""

import json

import pandas as pd

from config import PROJECT_ROOT, REPORTS_DIR

RESULTS_DIR = PROJECT_ROOT / "results"
ORDER = ["全部", "A", "B", "C", "D", "E"]
# 在不同環境重跑的 BASE：這個組員的實驗要跟它比，不能跟 Kaggle 的共同 BASE 比
OWN_BASE = {"D": ("D/exp_BASE_D本機.json", "D 在本機跑，跟 D 自己跑的 BASE（{base:.4f}）比，不是跟 Kaggle 的共同 BASE 比；"
                                           "同一份程式換環境，整體分數就差約 0.008。詳見 [results/D/README.md](D/README.md)。")}
NOISE = 0.01  # 只跑一個種子；差距小於這個值視為沒有差別


def load() -> pd.DataFrame:
    rows = []
    for p in sorted(RESULTS_DIR.glob("exp_*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        change = ", ".join(f"{k}={v}" for k, v in r.get("change", {}).items()) or "—"
        rows.append(dict(exp=r["exp"], member=r["member"], variable=r["variable"], change=change,
                         oof_pauc=r["oof_pauc"], minutes=r.get("minutes"), folds=r.get("fold_pauc")))
    tab = REPORTS_DIR / "cv_tabular.csv"
    if tab.exists():
        t = pd.read_csv(tab)
        for exp, model in (("E1", "Logistic Regression"), ("E2", "MLP (256-128, BN, Dropout)")):
            hit = t[t.model == model]
            if len(hit) and exp not in {r["exp"] for r in rows}:
                rows.append(dict(exp=exp, member="E", variable="輸入資料（只用表格）", change=model,
                                 oof_pauc=float(hit.oof_pauc.iloc[0]), minutes=None))
    lgb_txt = REPORTS_DIR / "cv_lgbm.txt"
    if lgb_txt.exists():
        for line in lgb_txt.read_text(encoding="utf-8").splitlines():
            if line.startswith("OOF pAUC"):
                rows.append(dict(exp="LGBM", member="E", variable="對照組（只用表格）", change="LightGBM",
                                 oof_pauc=float(line.split("=")[1].split()[0]), minutes=None))
    fusion = RESULTS_DIR / "E" / "fusion_results.csv"
    if fusion.exists() and "E3" not in {r["exp"] for r in rows}:
        f = pd.read_csv(fusion, index_col=0).oof_pauc
        hit = [k for k in f.index if "BASE" in k]
        if hit:
            rows.append(dict(exp="E3", member="E", variable="融合（Stacking）", change="LightGBM + BASE 圖片預測",
                             oof_pauc=float(f[hit[0]]), minutes=None, folds=None,
                             note=f"E3 用 `isic2024_submission` 跑，沒有 `exp_E3.json` 也沒有逐折分數，只有整體 OOF（`results/E/fusion_results.csv`）。"
                                  f"同一次跑裡單用 LightGBM 是 {float(f.iloc[0]):.4f}，Stacking 只比它高 {float(f[hit[0]] - f.iloc[0]):.4f}，"
                                  f"小於 {NOISE}，不能說圖片特徵有明確幫助。"))
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    df = load()
    if df.empty:
        print(f"{RESULTS_DIR} 裡還沒有 exp_*.json")
        return
    if "note" not in df:
        df["note"] = None
    hit = df[df.exp == "BASE"]
    base = float(hit.oof_pauc.iloc[0]) if len(hit) else None
    base_folds = hit.folds.iloc[0] if len(hit) else None
    own = {m: json.loads((RESULTS_DIR / path).read_text(encoding="utf-8")) for m, (path, _) in OWN_BASE.items()
           if (RESULTS_DIR / path).exists()}

    def compare(r):
        b, bf = (own[r.member]["oof_pauc"], own[r.member]["fold_pauc"]) if r.member in own else (base, base_folds)
        diff = r.oof_pauc - b if b is not None else float("nan")
        wins = (f"{sum(x > y for x, y in zip(r.folds, bf))}/5" if isinstance(r.folds, list) and isinstance(bf, list) else "—")
        return pd.Series(dict(vs_base=diff, wins=wins))

    df[["vs_base", "wins"]] = df.apply(compare, axis=1)
    df["order"] = df.member.map({m: i for i, m in enumerate(ORDER)})
    df = df.sort_values(["order", "exp"]).drop(columns="order")

    marks, notes = {}, []
    for m in own:
        marks[m] = "＊" * (len(notes) + 1)
        notes.append(marks[m] + " " + OWN_BASE[m][1].format(base=own[m]["oof_pauc"]))
    note_mark = {}
    for r in df[df.note.notna()].itertuples():
        note_mark[r.exp] = "†" * (len([k for k in note_mark]) + 1)
        notes.append(note_mark[r.exp] + " " + r.note)

    lines = ["# 全組實驗結果", "",
             f"共同基準 BASE：{base:.4f}（Kaggle，A、C、E 各跑一次每折完全相同）" if base is not None else "還沒有 BASE 結果", "",
             f"只跑一個隨機種子：「與 BASE 差」小於 {NOISE} 的都視為沒有差別，要一起看「5 折中贏 BASE」。", "",
             "| 編號 | 組員 | 變因 | 改了什麼 | OOF pAUC | 與 BASE 差 | 5 折中贏 BASE | 分鐘 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        diff = "—" if r.exp == "BASE" or pd.isna(r.vs_base) else f"{r.vs_base:+.4f}" + marks.get(r.member, "")
        mins = "—" if r.minutes is None or pd.isna(r.minutes) else f"{r.minutes:.0f}"
        change = r.change + note_mark.get(r.exp, "")
        wins = "—" if r.exp == "BASE" else r.wins
        lines.append(f"| {r.exp} | {r.member} | {r.variable} | {change} | {r.oof_pauc:.4f} | {diff} | {wins} | {mins} |")
    for n in notes:
        lines += ["", n]

    best = df[~df.exp.isin(["BASE", "LGBM", "FINAL"])].sort_values("oof_pauc", ascending=False).groupby("member").head(1)
    lines += ["", "## 各變因最好的設定（W15 合併用）", ""]
    for r in best.itertuples():
        ok = abs(r.vs_base) >= NOISE and r.wins in ("—", "4/5", "5/5")
        verdict = "有明確差別，可以合併" if ok and r.vs_base > 0 else f"差距在波動範圍內，建議維持 BASE 設定"
        if r.exp == "E3":
            verdict = "整體最高，但只比單用 LightGBM 高一點（見上方 †）"
        wins = "沒有逐折分數" if r.wins == "—" else f"贏 {r.wins} 折"
        lines.append(f"- {r.member}（{r.variable}）：{r.exp}，{r.oof_pauc:.4f}（與 BASE 差 {r.vs_base:+.4f}，{wins}）→ {verdict}")
    fin = df[df.exp == "FINAL"]
    if len(fin):
        f = fin.iloc[0]
        lines += ["", "## FINAL（合併各變因有效的設定）", "",
                  f"FINAL 改了 {f.change}，OOF {f.oof_pauc:.4f}。跟各單一設定比（同一套 5 折）："]
        fres = json.loads((RESULTS_DIR / "exp_FINAL.json").read_text(encoding="utf-8"))["fold_pauc"]
        for e in ["BASE"] + [x for x in ("A2", "B3") if x in set(df.exp)]:
            p = RESULTS_DIR / f"exp_{e}.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            w = sum(a > b for a, b in zip(fres, r["fold_pauc"]))
            lines.append(f"- 比 {e}（{r['oof_pauc']:.4f}）：差 {f.oof_pauc - r['oof_pauc']:+.4f}，5 折中贏 {w} 折")
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
