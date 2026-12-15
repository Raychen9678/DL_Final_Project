# ISIC 2024 皮膚癌偵測：深度學習期末專題

> 競賽：<https://www.kaggle.com/competitions/isic-2024-challenge>

給電腦看一張皮膚上痣或斑點的照片，加上病人的基本資料，讓它判斷這顆是不是皮膚癌。

## 先看哪一份？

第一次來，照 ① → ② → ③ 的順序看。

| 順序 | 你想 | 看這份 |
|---|---|---|
| ① | **搞懂這個專題在做什麼** | 👉 [docs/00_專題說明.md](docs/00_專題說明.md) |
| | 名詞看不懂（pAUC、OOF、BASE…） | [docs/00 名詞解釋](docs/00_專題說明.md#名詞解釋) |
| ② | **知道我負責哪個變因、什麼時候要交** | 👉 [docs/03_分工與時程.md](docs/03_分工與時程.md) |
| | **看全組進度：哪些做完了、還差什麼、誰要等誰**（實驗結構圖＋工作表） | 👉 [規劃分工表](https://claude.ai/artifact/NYxHWx3PvxhPo2VwDtiQBE) |
| ③ | 看我自己的任務卡（要跑什麼、簡報哪頁、報告寫哪節） | [docs/04_任務卡.md](docs/04_任務卡.md) |
| | 跑我負責的實驗（照步驟點，不用裝東西） | [docs/01_操作說明.md](docs/01_操作說明.md) |
| | 看整體做法、用了哪些模型、結果如何 | [docs/02_模型與實驗.md](docs/02_模型與實驗.md) |
| | **看全組實驗分數比較表** | 👉 [results/summary.md](results/summary.md) |
| | 寫書面報告 | [report/書面報告_草稿.md](report/書面報告_草稿.md) |
| | **看 W14 簡報（12/9 繳交）** | 👉 [Canva 簡報（W14）](https://www.canva.com/design/DAHdHKaLaYk/x6TBf7QC7NSlwMQSmaZYKg/edit) |
| | 看 W12 簡報（11/25 已繳交） | [Canva 簡報](https://www.canva.com/design/DAHbJGLOTRo/V8vQRciYleZlanllEZBFSA/edit) |

---

## 三十秒摘要

| 項目 | 內容 |
|---|---|
| 任務 | 二元分類：病灶是不是惡性 |
| 資料 | 401,059 張皮膚斑點照片，每張配一列表格資料（年齡、部位、大小…）；是皮膚癌的只有 **393 張（0.098%）**，來自 1,042 位病人 |
| 評分 | **pAUC**：只看「抓到 80% 以上癌症」時誤判多少良性，0–0.2，越高越好，亂猜約 0.02 |
| 方法 | 表格 MLP、圖片 CNN / ResNet / EfficientNet / ViT、多模態融合；LightGBM 當對照組 |
| 繳交 | Code Competition，在 Kaggle Notebook 提交；比賽已結束，可 Late Submission |

## 目前結果（pAUC，滿分 0.2）

| 模型 | pAUC |
|---|---|
| Logistic Regression（只用表格） | 0.103 |
| MLP（只用表格） | 0.159 |
| LightGBM（只用表格，對照組） | **0.161** |
| 圖片：EfficientNet-B0（BASE） | 0.138（Kaggle）／0.146（D 本機） |
| 圖片：ResNet-18（A2，目前最好的圖片模型） | **0.152** |
| 融合：多模態（E4，圖片＋表格一起訓練） | 0.151 |
| 融合：Stacking（E3，LightGBM＋圖片預測） | **0.163** |

**Kaggle 實際提交**（分數都是 pAUC，比賽結束後的 Late Submission）：

| 提交 | 用了什麼 | notebook | private | public |
|---|---|---|---|---|
| 第一次 | LightGBM，只用表格 | `isic2024_baseline.ipynb` | 0.14914 | 0.17137 |
| 第二次 | LightGBM＋BASE 圖片預測（Stacking） | `isic2024_submission_E3_BASE.ipynb` | 0.15861 | 0.17504 |
| 第三次（最終） | LightGBM＋B3 圖片預測（Stacking） | `isic2024_submission_E3_B3.ipynb` | 0.16204 | 0.17348 |

第一次的 private 0.149 與本地 CV 0.161 接近 → 按病人切的驗證方式可靠。

詳細結果與消融實驗 → [docs/02_模型與實驗.md](docs/02_模型與實驗.md)；全組比較表 → [results/summary.md](results/summary.md)

## 全組進度（12/14 更新）

📎 **W14 簡報（Canva，全組共用）**：<https://www.canva.com/design/DAHdHKaLaYk/x6TBf7QC7NSlwMQSmaZYKg/edit>

| 組員 | 變因 | 實驗 | 結果（OOF pAUC，與自己的 BASE 比） | 結論／W15 合併建議 | W14 簡報 |
|---|---|---|---|---|---|
| A 陳啟睿 | 模型架構 | ✅ A1–A3 | A1 0.086（−0.052）、A2 **0.152（+0.014）**、A3 0.149（+0.011） | 預訓練最重要；用 `resnet18` | ✅ [講稿](report/W14_組員A_模型架構.md)、[pptx](report/W14_組員A_模型架構.pptx) |
| B 楊凱祺 | 優化器與學習率 | ✅ B1–B4 | B1 0.124（−0.014）、B2 0.140（+0.002）、B3 **0.159（+0.021，5 折全贏）**、B4 0.122（−0.016） | 學習率最重要：1e-3 最好，太小（1e-4）或換 SGD 都變差；用 `lr=1e-3` → [results/B](results/B/README.md) | ⏳ |
| C 吳靜杰 | 正則化與資料增強 | ✅ C1–C4 | C1 0.105（−0.033）、C2 0.139（+0.001）、C3 0.141（+0.003）、C4 0.135（−0.003） | 一定要增強；Dropout 0 或 0.3 皆可 | ✅ [講稿](report/W14_組員C_正則化與資料增強.md) |
| D 邱梓豪 | 不平衡處理 | ✅ D1–D4（本機跑） | D1 0.136（−0.011）、D2 0.145（−0.002）、D3 0.148（+0.002）、D4 0.147（+0.001） | 抽樣太少會變差；1:20＋BCE 維持即可 → [results/D](results/D/README.md) | ⏳ |
| E 郭奕和 | 輸入資料與融合 | ✅ E1–E4、LightGBM（E3 只有整體分數，沒有 json） | E1 0.103、E2 0.159、LightGBM 0.161；E4 **0.151（+0.013，5 折全贏）**、E3 0.163（只比同次 LightGBM 高 0.005） | 圖片加表格有幫助，但表格本身資訊量較大；最終提交用 E3 流程 → [results/E](results/E/README.md) | ⏳（另負責整合 10 頁） |

**彙整時要注意**
- **BASE 在不同環境分數不同**：Kaggle 上 A、C 跑的 BASE 每折完全相同（0.1379，可重現）；D 在本機跑是 0.1463。所以 **D1–D4 要跟 D 自己的 BASE 比**（`results/summary.md` 已經自動這樣算，D 那幾列有 ＊ 註記）。
- **E 還缺檔案**：`results/E/README.md` 列的 `exp_BASE_E重跑.json`、`history_BASE.csv`、`figures/E/curves_BASE.png` 還沒上傳。
- 只跑一個隨機種子，差距小於約 0.01（各折標準差）的都視為沒有差別。目前超過這個門檻的只有：A2、A3、B3、E4 變好；A1、B1、B4、C1、D1 變差（D1 只超過一點，主要證據是 5 折輸 4 折）。

**接下來**
1. ✅ B 已上傳 B1–B4（12/13），全組比較表已更新
2. **G5**：B 的 `exp_B*.json` 到齊後再跑一次 `python src/collect_results.py`（A；D 的本機 BASE、E3 已自動處理）
3. **12/15（二）前**：✅ `FINAL`（ResNet-18＋學習率 1e-3）已跑完：0.1421，比 A2（0.1524）低 0.010、5 折全輸，比 B3（0.1593）低 0.017，兩個改善沒有相加 → 圖片模型用 B3（A）；Kaggle 重交 E3 流程、圖片特徵換成 ResNet-18，截 Leaderboard 圖（E）；投影片 15 頁以上＋第一版程式碼上傳 E-Learning（E 整合）
4. **12/16（三，W15）**：口頭報告兩場（老師場講方法、助教場 Demo 程式），每人講自己的變因和程式
5. **12/28（一）23:59**：書面報告 **.docx**，各人寫自己那一節（12/26 前交），A 整合定稿

每天的安排 → [docs/03 W15 時程](docs/03_分工與時程.md#w15-時程1216-報告)

## 快速開始（組員）

1. 下載 [`notebooks/isic2024_image_models.ipynb`](notebooks/isic2024_image_models.ipynb)
2. Kaggle 比賽頁 → **Code → New Notebook → File → Import Notebook**
3. 右側設定：**GPU**、**Internet On**
4. 把 `EXP = 'BASE'` 改成你的編號（[編號表](docs/03_分工與時程.md#實驗編號一覽)）→ **Save Version**

詳細步驟與出問題怎麼辦 → [docs/01_操作說明.md](docs/01_操作說明.md)

每個人要做什麼 → [docs/04_任務卡.md](docs/04_任務卡.md)

## W12 簡報（已繳交）

11/25 已繳交 8 頁簡報：<https://www.canva.com/design/DAHbJGLOTRo/V8vQRciYleZlanllEZBFSA/edit>

## 資料夾結構

```
├── README.md                 ← 你在這裡
├── docs/                     說明文件（照編號看）
│   ├── 00_專題說明.md            專題在做什麼、名詞解釋
│   ├── 01_操作說明.md            怎麼在 Kaggle 跑實驗
│   ├── 02_模型與實驗.md          整體做法、模型、各階段結果
│   ├── 03_分工與時程.md          誰負責哪個變因、實驗編號、時程
│   └── 04_任務卡.md              每個人的任務卡
├── notebooks/                在 Kaggle 上跑的 notebook
│   ├── isic2024_baseline.ipynb       表格模型 baseline + EDA 圖（輸出在 figures/baseline）
│   ├── isic2024_image_models.ipynb   圖片實驗通用版（改 EXP 跑不同設定）
│   ├── isic2024_image_models_A_all.ipynb  A 一次跑完 BASE、A1–A3
│   ├── isic2024_image_models_B_all.ipynb  B 一次跑完 B1–B4
│   ├── isic2024_image_models_C_all.ipynb  C 一次跑完 BASE、C1–C4
│   ├── isic2024_image_models_D_all.ipynb  D 的 Kaggle 版（D 實際是用下面的本機版跑，程式相同）
│   ├── isic2024_image_models_D_all_local.ipynb  D 本機版（實際結果，含 BASE、D1–D4 輸出）
│   ├── isic2024_multimodal.ipynb     E4 多模態網路
│   ├── isic2024_submission.ipynb     E3 融合（通用版，自動偵測 Input 裡的圖片實驗）
│   ├── isic2024_FINAL.ipynb          FINAL（ResNet-18＋lr 1e-3，0.1421）
│   ├── isic2024_B3_rerun.ipynb       重跑 B3，產生最終提交要用的模型權重
│   ├── isic2024_submission_E3_BASE.ipynb  第二次 Kaggle 提交（LightGBM＋BASE）
│   └── isic2024_submission_E3_B3.ipynb    最終 Kaggle 提交（LightGBM＋B3）
├── src/                      本機跑的 Python 程式
│   ├── config.py           路徑與參數
│   ├── download_data.py    下載資料
│   ├── eda.py              資料分析（產生 figures/eda_*.png）
│   ├── features.py         特徵、共用的 5 折切分
│   ├── metric.py           官方 pAUC
│   ├── train_lgbm.py       LightGBM
│   ├── train_mlp.py        LR、MLP、消融實驗
│   └── collect_results.py  彙整全組結果 → results/summary.md
├── results/                實驗分數（說明見 results/README.md）
│   ├── summary.md              👉 全組比較表
│   ├── exp_*.json              每個實驗的分數
│   └── A/ C/ D/ E/             各組員的訓練紀錄和說明
├── figures/                圖
│   ├── eda_*.png、05–08_*.png  資料分析、表格模型的圖（docs 和報告有用到）
│   ├── baseline/               baseline notebook 的輸出圖
│   └── A/ C/ D/ E/             各組員實驗的圖（Kaggle 跑完直接產生）
├── report/                 W14 各人報告（A、C）、書面報告草稿
└── data/、models/、reports/  執行後產生（不上傳）
```

## 資料來源

- SLICE-3D 資料集，DOI [10.34970/2024-slice-3d](https://doi.org/10.34970/2024-slice-3d)，CC-BY-NC 4.0
- 資料集論文：[Scientific Data, 10.1038/s41597-024-03743-w](https://doi.org/10.1038/s41597-024-03743-w)
