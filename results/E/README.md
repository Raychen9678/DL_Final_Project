# 組員 E：輸入資料與融合

比較「只用表格」「只用圖片」「圖片＋表格融合」三種輸入。

- **BASE**（只用圖片）：用 `notebooks/isic2024_image_models.ipynb` 在 Kaggle GPU 上跑，約 36 分鐘。
- **E4 多模態**：用 `notebooks/isic2024_multimodal.ipynb` 在 Kaggle GPU 上跑，約 36 分鐘。
- **E3 Stacking**：用 `notebooks/isic2024_submission.ipynb`（Internet 關閉），把 BASE 的圖片預測當特徵丟進 LightGBM。
- **E1、E2、LGBM**（只用表格）：由 `src/train_mlp.py`、`src/train_lgbm.py` 在本機跑出，結果記在 `reports/`，見 `../summary.md`。

E4 其他設定都跟 BASE 一樣（EfficientNet-B0、圖片 128px、AdamW 3e-4、基本增強、Dropout 0.3、良性:惡性 = 20:1、10 epoch、早停 3），只多一條 metadata 分支。

| 編號 | 輸入 | 做法 | OOF pAUC | 與 BASE 差 | 5 折中贏 BASE | 各折平均 ± 標準差 | 分鐘 |
|---|---|---|---|---|---|---|---|
| BASE | 只用圖片 | EfficientNet-B0 | 0.1379 | — | — | 0.140 ± 0.017 | 35.8 |
| E1 | 只用表格 | Logistic Regression | 0.1026 | −0.0353 | — | — | — |
| E2 | 只用表格 | MLP（256-128, BN, Dropout） | 0.1593 | +0.0214 | — | — | — |
| LGBM | 只用表格 | LightGBM（對照組） | 0.1608 | +0.0229 | — | — | — |
| E4 | 圖片 ＋ 表格 | 多模態：EfficientNet-B0 ＋ metadata MLP，一起訓練 | 0.1505 | +0.0126 | **5/5** | 0.153 ± 0.018 | 36.2 |
| E3 | 圖片 ＋ 表格 | Stacking：LightGBM ＋ BASE 圖片預測 | **0.1631** | +0.0252 | 無逐折分數 | — | — |

E4 各折分數：

| 編號 | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| BASE | 0.135 | 0.122 | 0.160 | 0.129 | 0.156 |
| E4 | 0.145 | 0.131 | 0.173 | 0.146 | 0.170 |
| E4 − BASE | +0.010 | +0.009 | +0.013 | +0.017 | +0.014 |

E3 的 CV 比較（同一次跑，`fusion_results.csv`）：

| 設定 | OOF pAUC |
|---|---|
| LightGBM（只用 metadata） | 0.1579 |
| LightGBM ＋ BASE 圖片預測 | 0.1631 |
| LightGBM ＋ 全部圖片模型 | 0.1631（這次只有 BASE 一個圖片模型，所以與上一列相同） |

**結論**
- **在圖片模型裡加入 metadata 有幫助**：E4 比 BASE 高 0.0126，5 折全贏，每折都高 0.009–0.017。差距大於 C 組那些 ±0.003 的差別。
- **但圖片＋表格的 E4（0.1505）仍低於只用表格的 MLP（0.1593）和 LightGBM（0.1608）**。在這份資料裡，表格特徵的資訊量似乎比圖片大（這是從分數推測，沒有另外做實驗驗證）。
- **Stacking（E3）分數最高（0.1631），但贏得很少**：比同一次跑裡單用 LightGBM 的 0.1579 高 0.0052，比對照組 LGBM（0.1608）只高 0.0023。E3 沒有逐折分數，無法判斷是否超出各折波動（約 ±0.017），不能下結論說圖片特徵有明確幫助。
- **兩種融合方式（E3 兩階段、E4 端到端）在這次實驗中，E3 較好**。E3 是以 LightGBM 為主體、圖片預測只是多一個特徵；E4 是圖片網路為主體，表格只是一條分支。
- **W15 建議**：最終提交沿用 E3 流程，加入全組最好的圖片模型（目前是 A2 ResNet-18）當特徵，再比較有無圖片特徵的 CV。E4 若要再試，可把骨幹換成 ResNet-18（沒測過）。

**檔案**
- `../exp_E4.json`：E4 的設定與分數（全組彙整用）
- `exp_BASE_E重跑.json`：E 重跑的 BASE（與 `../exp_BASE.json` 每折分數相同）
- `history_E4.csv`、`history_BASE.csv`：每個 fold、每個 epoch 的 train_loss / val_loss / val_pAUC
- `fusion_results.csv`：E3 三種設定的 OOF pAUC
- 圖：`figures/E/curves_E4.png`、`figures/E/curves_BASE.png`
- OOF 預測檔（`oof_E4.csv`、`oof_BASE.csv`，每個約 13 MB）、模型權重和 `submission.csv` 沒放進 GitHub，在 Kaggle notebook 的 Output
