# 全組實驗結果

共同基準 BASE：0.1379（Kaggle，A、C、E 各跑一次每折完全相同）

只跑一個隨機種子：「與 BASE 差」小於 0.01 的都視為沒有差別，要一起看「5 折中贏 BASE」。

| 編號 | 組員 | 變因 | 改了什麼 | OOF pAUC | 與 BASE 差 | 5 折中贏 BASE | 分鐘 |
|---|---|---|---|---|---|---|---|
| BASE | 全部 | 共同基準 | — | 0.1379 | — | — | 40 |
| A1 | A | 模型架構 | model=simple_cnn, lr=0.001, pretrained=False | 0.0864 | -0.0515 | 0/5 | 32 |
| A2 | A | 模型架構 | model=resnet18 | 0.1524 | +0.0144 | 5/5 | 36 |
| A3 | A | 模型架構 | model=vit_tiny, lr=0.0001 | 0.1493 | +0.0114 | 5/5 | 36 |
| C1 | C | 資料增強 | aug=none | 0.1051 | -0.0328 | 1/5 | 23 |
| C2 | C | 資料增強 | aug=strong | 0.1388 | +0.0009 | 3/5 | 40 |
| C3 | C | Dropout | dropout=0.0 | 0.1407 | +0.0028 | 3/5 | 33 |
| C4 | C | 資料增強 | aug=strong, dropout=0.0 | 0.1346 | -0.0033 | 3/5 | 41 |
| D1 | D | 抽樣比例 | neg_ratio=5 | 0.1358 | -0.0105＊ | 1/5 | 23 |
| D2 | D | 抽樣比例 | neg_ratio=50 | 0.1445 | -0.0018＊ | 3/5 | 56 |
| D3 | D | 加權 loss | loss=pos_weight, pos_weight=5.0 | 0.1482 | +0.0019＊ | 3/5 | 31 |
| D4 | D | Focal loss | loss=focal | 0.1469 | +0.0007＊ | 3/5 | 36 |
| E1 | E | 輸入資料（只用表格） | Logistic Regression | 0.1026 | -0.0353 | — | — |
| E2 | E | 輸入資料（只用表格） | MLP (256-128, BN, Dropout) | 0.1593 | +0.0214 | — | — |
| E3 | E | 融合（Stacking） | LightGBM + BASE 圖片預測† | 0.1631 | +0.0252 | — | — |
| E4 | E | 多模態融合 | input=image + metadata | 0.1505 | +0.0126 | 5/5 | 36 |
| LGBM | E | 對照組（只用表格） | LightGBM | 0.1608 | +0.0229 | — | — |

＊ D 在本機跑，跟 D 自己跑的 BASE（0.1463）比，不是跟 Kaggle 的共同 BASE 比；同一份程式換環境，整體分數就差約 0.008。詳見 [results/D/README.md](D/README.md)。

† E3 用 `isic2024_submission` 跑，沒有 `exp_E3.json` 也沒有逐折分數，只有整體 OOF（`results/E/fusion_results.csv`）。同一次跑裡單用 LightGBM 是 0.1579，Stacking 只比它高 0.0052，小於 0.01，不能說圖片特徵有明確幫助。

## 各變因最好的設定（W15 合併用）

- E（融合（Stacking））：E3，0.1631（與 BASE 差 +0.0252，沒有逐折分數）→ 整體最高，但只比單用 LightGBM 高一點（見上方 †）
- A（模型架構）：A2，0.1524（與 BASE 差 +0.0144，贏 5/5 折）→ 有明確差別，可以合併
- D（加權 loss）：D3，0.1482（與 BASE 差 +0.0019，贏 3/5 折）→ 差距在波動範圍內，建議維持 BASE 設定
- C（Dropout）：C3，0.1407（與 BASE 差 +0.0028，贏 3/5 折）→ 差距在波動範圍內，建議維持 BASE 設定
