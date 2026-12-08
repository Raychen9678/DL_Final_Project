# 全組實驗結果

共同基準 BASE：0.1379

| 編號 | 組員 | 變因 | 改了什麼 | OOF pAUC | 與 BASE 差 | 分鐘 |
|---|---|---|---|---|---|---|
| BASE | 全部 | 共同基準 | — | 0.1379 | — | 40 |
| A1 | A | 模型架構 | model=simple_cnn, lr=0.001, pretrained=False | 0.0864 | -0.0515 | 32 |
| A2 | A | 模型架構 | model=resnet18 | 0.1524 | +0.0144 | 36 |
| A3 | A | 模型架構 | model=vit_tiny, lr=0.0001 | 0.1493 | +0.0114 | 36 |
| C1 | C | 資料增強 | aug=none | 0.1051 | -0.0328 | 23 |
| C2 | C | 資料增強 | aug=strong | 0.1388 | +0.0009 | 40 |
| C3 | C | Dropout | dropout=0.0 | 0.1407 | +0.0028 | 33 |
| C4 | C | 資料增強 | aug=strong, dropout=0.0 | 0.1346 | -0.0033 | 41 |
| D1 | D | 抽樣比例 | neg_ratio=5 | 0.1358 | -0.0105＊ | 23 |
| D2 | D | 抽樣比例 | neg_ratio=50 | 0.1445 | -0.0018＊ | 56 |
| D3 | D | 加權 loss | loss=pos_weight, pos_weight=5.0 | 0.1482 | +0.0019＊ | 31 |
| D4 | D | Focal loss | loss=focal | 0.1469 | +0.0007＊ | 36 |
| E1 | E | 輸入資料（只用表格） | Logistic Regression | 0.1026 | -0.0353 | — |
| E2 | E | 輸入資料（只用表格） | MLP (256-128, BN, Dropout) | 0.1593 | +0.0214 | — |
| LGBM | E | 對照組（只用表格） | LightGBM | 0.1608 | +0.0229 | — |

＊ D 在本機跑，跟 D 自己跑的 BASE（0.1463）比，不是跟 0.1379 比；詳見 [results/D/README.md](D/README.md)。

## 各變因最好的設定（W15 合併用）

- E（對照組（只用表格））：LGBM，0.1608
- A（模型架構）：A2，0.1524
- C（Dropout）：C3，0.1407
- D（不平衡處理）：D3，0.1482（只比 D 的 BASE 高 0.002，在波動範圍內，建議維持 BASE 設定）
