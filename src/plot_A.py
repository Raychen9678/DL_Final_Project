"""組員 A（模型架構）W14 用的兩張圖，讀 results/ 裡的 Kaggle 結果：

    python src/plot_A.py

figures/A/A_pauc_comparison.png  四種架構的 OOF pAUC 與各 fold 分數
figures/A/A_pretrain_vs_scratch.png  從零訓練（A1）與預訓練（A2）每一折的驗證曲線
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures" / "A"
plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GRAY = "#2b74d6", "#e8673a", "#b5b2a8"

EXPS = [("BASE", "BASE\nEfficientNet-B0"), ("A1", "A1\nSimple CNN（從零）"),
        ("A2", "A2\nResNet-18"), ("A3", "A3\nViT-Tiny")]


def load(e):
    return json.loads((RES / f"exp_{e}.json").read_text(encoding="utf-8"))


def pauc_plot():
    r = {e: load(e) for e, _ in EXPS}
    base = r["BASE"]["oof_pauc"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    lab = ax.get_yaxis_transform()  # x 用軸的比例（1 = 右邊框），y 用資料座標
    for i, (e, label) in enumerate(EXPS):
        y = len(EXPS) - 1 - i
        f = r[e]["fold_pauc"]
        c = ORANGE if e == "A1" else BLUE
        ax.plot([min(f), max(f)], [y, y], color=GRAY, lw=2, zorder=1)
        ax.scatter(f, [y] * len(f), s=40, facecolor="white", edgecolor=c, lw=2, zorder=2)
        ax.scatter([r[e]["oof_pauc"]], [y], s=110, color=c, zorder=3)
        diff = "" if e == "BASE" else f"  ({r[e]['oof_pauc'] - base:+.4f})"
        ax.text(1.02, y, f"{r[e]['oof_pauc']:.4f}{diff}", va="center", ha="left", fontsize=11, transform=lab)
        ax.text(1.02, y - 0.3, f"{r[e]['params_m']:.1f}M 參數 · {r[e]['minutes']:.0f} 分", va="center",
                ha="left", fontsize=9, color="#666666", transform=lab)
    ax.axvline(base, color=GRAY, ls="--", lw=1.5, zorder=0)
    ax.text(base + 0.001, -0.75, f"BASE {base:.3f}", color="#666666", fontsize=10)
    ax.set_yticks(range(len(EXPS)))
    ax.set_yticklabels([lab for _, lab in reversed(EXPS)], fontsize=10.5, color="#444444")
    ax.set_xlim(0.055, 0.185); ax.set_ylim(-0.95, len(EXPS) - 0.5)
    ax.set_xlabel("pAUC（TPR ≥ 80%）", color="#444444")
    ax.set_title("A 組：模型架構｜大點 = 5 折 OOF pAUC，小圈 = 各 fold", fontsize=13, loc="left")
    ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "A_pauc_comparison.png", dpi=200)
    plt.close(fig)


def curves_plot():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, e, title, c in [(axes[0], "A1", "A1 Simple CNN：從零訓練", ORANGE),
                            (axes[1], "A2", "A2 ResNet-18：ImageNet 預訓練", BLUE)]:
        h = pd.read_csv(RES / "A" / f"history_{e}.csv")
        for k, d in h.groupby("fold"):
            ax.plot(d.epoch + 1, d.val_pauc, color=c, alpha=0.75, lw=1.6, marker="o", ms=3)
        best = h.groupby("fold").val_pauc.max()
        ax.set_title(f"{title}\n各折最佳驗證 pAUC {best.min():.3f}–{best.max():.3f}", fontsize=11.5, loc="left")
        ax.set_xlabel("epoch"); ax.set_xticks(range(1, 11)); ax.set_xlim(0.5, 10.5)
        ax.grid(color="#e6e6e6"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("驗證 pAUC（驗證子集）")
    axes[0].set_ylim(0.02, 0.19)
    fig.suptitle("每條線是一個 fold；同一折比較，預訓練的最好成績 5 折都比從零訓練高，而且各折差距小很多",
                 fontsize=11, x=0.01, ha="left", color="#444444")
    fig.tight_layout()
    fig.savefig(OUT / "A_pretrain_vs_scratch.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pauc_plot()
    curves_plot()
    print("saved to", OUT)
