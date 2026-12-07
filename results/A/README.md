# 組員 A：模型架構

用 `notebooks/isic2024_image_models_A_all.ipynb` 一次跑完 `BASE → A1 → A2 → A3`（Kaggle GPU T4 x2，共約 2.3 小時）。
其他設定都跟 BASE 一樣（圖片 128px、AdamW、基本增強、Dropout 0.3、良性:惡性 = 20:1、10 epoch、早停 3）。

| 編號 | 架構 | 預訓練 | 學習率 | 參數量 | OOF pAUC | 與 BASE 差 | 5 折中贏 BASE | 各折平均 ± 標準差 | 分鐘 |
|---|---|---|---|---|---|---|---|---|---|
| BASE | EfficientNet-B0 | ImageNet | 3e-4 | 4.01M | 0.1379 | — | — | 0.140 ± 0.017 | 36.6 |
| A1 | Simple CNN（自己搭，4 層卷積區塊） | 無 | 1e-3 | 1.17M | 0.0864 | −0.0515 | 0/5 | 0.108 ± 0.034 | 31.6 |
| A2 | ResNet-18 | ImageNet | 3e-4 | 11.18M | **0.1524** | **+0.0144** | **5/5** | 0.158 ± 0.012 | 36.0 |
| A3 | ViT-Tiny（patch 16） | ImageNet | 1e-4 | 5.50M | 0.1493 | +0.0114 | 5/5 | 0.157 ± 0.015 | 35.8 |

**結論**
- **預訓練最重要**：三個 ImageNet 預訓練模型都在 0.138–0.152；從零訓練的 Simple CNN 只有 0.086，而且各折差很多（0.063–0.158），不穩定。40 萬張圖裡只有約 300 張惡性，從零學不出足夠的特徵。
- **ResNet-18、ViT-Tiny 都穩定贏 BASE（EfficientNet-B0）**：5 折全贏，差距（+0.011～+0.014）也大於 C 組那些 ±0.003 的差別。
- **ResNet-18 和 ViT-Tiny 之間沒有明顯差別**：只差 0.003，5 折中 3:2，在波動範圍內。ViT-Tiny 參數量只有一半。
- **BASE 可重現**：這次 BASE 每一折的分數跟組員 C 跑的完全一樣（固定隨機種子），證明大家用同一份程式結果一致（Round 0）。
- **W15 合併建議**：`model='resnet18'`（或 `vit_tiny`, `lr=1e-4`）。

**要注意的地方（口試會被問）**
- A1、A3 除了架構也改了學習率（從零訓練用較大的 1e-3、ViT 微調用較小的 1e-4，都是常見做法），所以差異不完全只來自架構。
- ViT 的輸入正規化用 mean = std = 0.5（跟它預訓練時一樣），CNN 用 ImageNet 統計量。
- A1 的 OOF pAUC（0.086）比各折平均（0.108）低：OOF 是把 5 個模型的預測合在一起排序，從零訓練的模型每折輸出的機率尺度差很多，合在一起會互相干擾。預訓練模型這個落差小很多。
- 比較圖右邊「各 epoch 平均曲線」：早停的折後面就沒有點，後段 epoch 只平均到還在跑的折（A1 尤其明顯），看趨勢就好。
- 只跑一個隨機種子；差距小於約 0.01 的都不該下結論。

**檔案**
- `../exp_A1.json`～`../exp_A3.json`：設定與分數（全組彙整用）
- `exp_BASE_A重跑.json`：A 這次重跑的 BASE（與 `../exp_BASE.json` 每折分數相同）
- `history_*.csv`：每個 fold、每個 epoch 的 train_loss / val_loss / val_pAUC
- `summary_A.csv`：四個實驗總表
- 圖：`figures/A/A_comparison.png`（pAUC、參數量、驗證曲線）、各實驗訓練曲線 `figures/A/curves_*.png`
- OOF 預測檔（每個 13 MB）沒放進 GitHub，在 Kaggle notebook `isic2024_image_models_A_all` 的 Output
