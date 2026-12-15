# 畫 FINAL、A2、B3 的訓練 loss 對比圖 → figures/FINAL/FINAL_vs_A2_B3_train_loss.png
# 用法：python src/plot_final_loss.py（另外輸出投影片用的小圖 *_slide.png）
import csv, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..")
plt.rcParams['font.family'] = ['Microsoft JhengHei']
plt.rcParams['axes.unicode_minus'] = False
S = [('A2', 'ResNet-18，學習率 3e-4', 'results/A/history_A2.csv', '#257de0'),
     ('B3', 'EfficientNet-B0，學習率 1e-3', 'results/B/history_B3.csv', '#f47230'),
     ('FINAL', 'ResNet-18，學習率 1e-3', 'results/FINAL/history_FINAL.csv', '#00b894')]
TXT, SUB = '#1f1f1f', '#6b6b6b'
fig, ax = plt.subplots(figsize=(10, 5.4), dpi=200)
label_y = {}
for code, desc, p, col in S:
    rows = list(csv.DictReader(open(os.path.join(root, p), encoding='utf8')))
    folds = {}
    for r in rows:
        folds.setdefault(int(r['fold']), []).append((int(r['epoch']) + 1, float(r['train_loss'])))
    for v in folds.values():
        ax.plot([e for e, _ in v], [l for _, l in v], color=col, lw=1, alpha=0.28, zorder=1)
    eps = sorted({e for v in folds.values() for e, _ in v})
    mean = []
    for ep in eps:
        vals = [l for v in folds.values() for e, l in v if e == ep]
        mean.append(sum(vals) / len(vals))
    ax.plot(eps, mean, color=col, lw=2.2, marker='o', ms=5, mec='white', mew=1.2,
            label=f'{code}（{desc}）', zorder=3)
    e7 = [l for v in folds.values() for e, l in v if e == 7]
    label_y[code] = (mean[6], min(e7), max(e7))
lines = ['第 7 輪（5 折都還在訓練的最後一輪）各折訓練 loss：'] + [f'{c}：{label_y[c][1]:.3f}–{label_y[c][2]:.3f}' for c in ('FINAL', 'A2', 'B3')]
ax.text(7.12, 0.205, '\n'.join(lines), color=TXT, fontsize=10, va='top', linespacing=1.6)
ax.axvline(7, color='#bdbdbd', lw=1, ls='--', zorder=0)
ax.set_xlabel('訓練輪數（epoch）', color=TXT)
ax.set_ylabel('訓練 loss（BCE，越低＝訓練資料學得越好）', color=TXT)
ax.set_xticks(range(1, 11))
ax.grid(axis='y', color='#e7e7e7', lw=0.8)
ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
for s in ['left', 'bottom']:
    ax.spines[s].set_color('#bdbdbd')
ax.tick_params(colors=SUB)
ax.set_title('從第 2 輪開始，FINAL 的訓練 loss 每一輪都比 A2、B3 高', loc='left', color=TXT, fontsize=14, fontweight='bold')
ax.legend(frameon=False, loc='upper right', fontsize=10)
fig.text(0.01, 0.01, '粗線＝5 折平均（只平均還沒 early stop 的折），細線＝各折。'
         '資料：results/A/history_A2.csv、results/B/history_B3.csv、results/FINAL/history_FINAL.csv',
         color=SUB, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = os.path.join(root, 'figures/FINAL/FINAL_vs_A2_B3_train_loss.png')
fig.savefig(out, facecolor='white')
print(out)

# ---- 投影片用的小圖（第 21 頁右上，約 6 × 2.4 吋，字放大） ----
BG = '#faf9f5'  # 投影片背景色
short = {'A2': 'ResNet-18，3e-4', 'B3': 'EfficientNet-B0，1e-3', 'FINAL': 'ResNet-18，1e-3'}
fig, ax = plt.subplots(figsize=(6.0, 2.45), dpi=300)
for code, desc, p, col in S:
    rows = list(csv.DictReader(open(os.path.join(root, p), encoding='utf8')))
    folds = {}
    for r in rows:
        folds.setdefault(int(r['fold']), []).append((int(r['epoch']) + 1, float(r['train_loss'])))
    for v in folds.values():
        ax.plot([e for e, _ in v], [l for _, l in v], color=col, lw=0.8, alpha=0.25, zorder=1)
    eps = sorted({e for v in folds.values() for e, _ in v})
    mean = [sum(l for v in folds.values() for e, l in v if e == ep) /
            sum(1 for v in folds.values() for e, _ in v if e == ep) for ep in eps]
    ax.plot(eps, mean, color=col, lw=2, marker='o', ms=3.5, mec='white', mew=0.8,
            label=f'{code}：{short[code]}', zorder=3)
ax.axvline(7, color='#bdbdbd', lw=0.8, ls='--', zorder=0)
ax.text(7.1, 0.165, '第 7 輪', color=SUB, fontsize=10.5, va='center')
ax.set_xlabel('epoch（訓練輪數）', color=TXT, fontsize=11, labelpad=1)
ax.set_ylabel('訓練 loss', color=TXT, fontsize=11)
ax.set_xticks(range(1, 11)); ax.set_ylim(0.075, 0.26); ax.set_yticks([0.10, 0.15, 0.20, 0.25])
ax.grid(axis='y', color='#e7e7e7', lw=0.6); ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
for s in ['left', 'bottom']:
    ax.spines[s].set_color('#bdbdbd')
ax.tick_params(colors=SUB, labelsize=10)
ax.legend(frameon=False, loc='upper right', fontsize=10.5, handlelength=1.4)
fig.tight_layout(pad=0.3)
out2 = os.path.join(root, 'figures/FINAL/FINAL_vs_A2_B3_train_loss_slide.png')
fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
fig.savefig(out2, facecolor=BG)
print(out2)
