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
| | 寫書面報告 | [report/書面報告_草稿.md](report/書面報告_草稿.md) |
| | 一份 PDF 看懂整個專題（9 頁：現在該做什麼、方法、結果、分工） | [docs/ISIC2024_專題說明.pdf](docs/ISIC2024_專題說明.pdf) |
| | **看 W14 簡報（12/9 繳交）** | 👉 [Canva 簡報（W14）](https://www.canva.com/design/DAHdHKaLaYk/x6TBf7QC7NSlwMQSmaZYKg/edit) |
| | 看 W12 簡報 | [Canva 簡報](https://www.canva.com/design/DAHbJGLOTRo/V8vQRciYleZlanllEZBFSA/edit) |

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

**Kaggle 實際提交**（LightGBM）：private **0.149**、public 0.171，與本地 CV 0.161 接近 → 按病人切的驗證方式可靠。

詳細結果與消融實驗 → [docs/02_模型與實驗.md](docs/02_模型與實驗.md)；全組比較表 → [results/summary.md](results/summary.md)

## 全組進度（12/8 晚上更新）

📎 **W14 簡報（Canva，全組共用）**：<https://www.canva.com/design/DAHdHKaLaYk/x6TBf7QC7NSlwMQSmaZYKg/edit>

| 組員 | 變因 | 實驗 | 結果（OOF pAUC，與自己的 BASE 比） | 結論／W15 合併建議 | W14 簡報 |
|---|---|---|---|---|---|
| A 陳啟睿 | 模型架構 | ✅ A1–A3 | A1 0.086（−0.052）、A2 **0.152（+0.014）**、A3 0.149（+0.011） | 預訓練最重要；用 `resnet18` | ✅ [講稿](report/W14_組員A_模型架構.md)、[pptx](report/W14_組員A_模型架構.pptx) |
| B 楊凱祺 | 優化器與學習率 | ⏳ B1–B4 未上傳（notebook `isic2024_image_models_B_all` 已備好） | B0 先導（MLP）：SGD 0.158／Adam 0.150／AdamW 0.154 | — | ⏳ |
| C 吳靜杰 | 正則化與資料增強 | ✅ C1–C4 | C1 0.105（−0.033）、C2 0.139（+0.001）、C3 0.141（+0.003）、C4 0.135（−0.003） | 一定要增強；Dropout 0 或 0.3 皆可 | ✅ [講稿](report/W14_組員C_正則化與資料增強.md) |
| D 邱梓豪 | 不平衡處理 | ✅ D1–D4（本機跑） | D1 0.136（−0.011）、D2 0.145（−0.002）、D3 0.148（+0.002）、D4 0.147（+0.001） | 抽樣太少會變差；1:20＋BCE 維持即可 → [results/D](results/D/README.md) | ⏳ |
| E 郭奕和 | 輸入資料與融合 | ✅ E1–E4、LightGBM（E3 只有整體分數，沒有 json） | E1 0.103、E2 0.159、LightGBM 0.161；E4 **0.151（+0.013，5 折全贏）**、E3 0.163（只比同次 LightGBM 高 0.005） | 圖片加表格有幫助，但表格本身資訊量較大；最終提交用 E3 流程 → [results/E](results/E/README.md) | ⏳（另負責整合 10 頁） |

**彙整時要注意**
- **BASE 在不同環境分數不同**：Kaggle 上 A、C 跑的 BASE 每折完全相同（0.1379，可重現）；D 在本機跑是 0.1463。所以 **D1–D4 要跟 D 自己的 BASE 比**，`results/summary.md` 裡 D 那幾列的「與 BASE 差」（以 0.1379 算）不能直接用。
- **E 還缺檔案**：`results/E/README.md` 列的 `exp_BASE_E重跑.json`、`history_BASE.csv`、`figures/E/curves_BASE.png` 還沒上傳；`results/E/oof_E4.csv`（14 MB）README 說不放 GitHub 但其實傳上來了。
- 只跑一個隨機種子，差距小於約 0.01（各折標準差）的都視為沒有差別。目前超過這個門檻的只有：A2、A3、E4 變好；A1、C1、D1 變差（D1 只超過一點，主要證據是 5 折輸 4 折）。

**接下來**
1. **W14（12/9）**：B 上傳 B1–B4；B、D、E 完成各自 2 頁；E 補齊缺的檔案、整合 10 頁簡報並繳交（R7）
2. **G5**：B 的 `exp_B*.json` 到齊後再跑一次 `python src/collect_results.py`（A；D 的本機 BASE、E3 已自動處理）
3. **W15**：`FINAL` 合併各變因確定有效的設定（目前圖片模型只有 A 的 `resnet18`），跟 BASE 比；最終 Kaggle 提交用 E3 流程，把圖片特徵換成 ResNet-18（E）；GitHub 程式定版（A）
4. **W17（12/30）**：書面報告各人寫自己那一節，A 整合定稿

## 快速開始（組員）

1. 下載 [`notebooks/isic2024_image_models.ipynb`](notebooks/isic2024_image_models.ipynb)
2. Kaggle 比賽頁 → **Code → New Notebook → File → Import Notebook**
3. 右側設定：**GPU**、**Internet On**
4. 把 `EXP = 'BASE'` 改成你的編號（[編號表](docs/03_分工與時程.md#實驗編號一覽)）→ **Save Version**

詳細步驟與出問題怎麼辦 → [docs/01_操作說明.md](docs/01_操作說明.md)

每個人要做什麼 → [docs/04_任務卡.md](docs/04_任務卡.md)

## W12 繳交檢核表（11/25 前）

📎 **簡報（Canva）**：<https://www.canva.com/design/DAHbJGLOTRo/V8vQRciYleZlanllEZBFSA/edit>

老師要求：清晰易懂的簡報 **5 頁以上**（標題頁不算），一組一份。我們的簡報共 8 頁。

| 老師要求 | 簡報頁 | 內容 | 參考來源 | 負責人 |
|---|---|---|---|---|
| （標題頁） | P1 封面 | 題目、組號、組員 | — | E |
| 介紹競賽任務 | P2 任務與評分 | 二元分類、pAUC（TPR ≥ 80%）、Code Competition | 競賽頁 | B |
| 舉例說明資料的長相 | P3 資料的長相 | 3 張惡性 + 3 張良性病灶圖、metadata 範例 | ISIC 官方資料 | C |
| 資料分析：類別、變數分布 | P4 資料分析（一） | 類別長條圖、每人圖片數直方圖、各部位惡性比例 | 本組自寫 `src/eda.py` | D |
| 資料分析：目標與特徵的關係 | P5 資料分析（二） | 相關性熱力圖、箱型圖、只看一個欄位 vs 組合 70 個欄位的誤判比較 | 本組 baseline notebook | D |
| 預期的實作方法（**附來源**） | P6 方法 | 模型規劃、共同訓練設定 | **3 個 Kaggle 連結（已附）** | A |
| 初步實驗結果 | P7 初步結果 | LR 0.103 / MLP 0.159 / LightGBM 0.161、ROC 圖 | 本組實驗 | E |
| 分工模式 | P8 分工 | 變因分工表、Round 制時程 | — | E |

**繳交前最後確認**（E 負責）
- [ ] 封面組號、所有 `[組員 X]` 換成真名
- [x] P7 填入 Kaggle 分數（private 0.149 / public 0.171）
- [ ] 8 頁逐頁看過，沒有跑版
- [ ] 參考 Kaggle Code 的頁面都附上網址（目前只有 P6，已附）
- [ ] 簡報頁 **Share → Export → PowerPoint** 匯出後繳交

每人檢查自己負責的那頁內容，講稿在每頁的備註欄。

## 資料夾結構

```
├── README.md
├── docs/                         說明文件：00 專題說明、01 操作說明、02 模型與實驗、03 分工與時程、04 任務卡
├── notebooks/
│   ├── isic2024_baseline.ipynb       metadata baseline + EDA 圖
│   ├── isic2024_image_models.ipynb   圖片實驗（改 EXP 跑不同設定）
│   ├── isic2024_image_models_A_all.ipynb  組員 A 一次跑完 BASE、A1–A3＋架構比較圖
│   ├── isic2024_image_models_B_all.ipynb  組員 B 一次跑完 B1–B4
│   ├── isic2024_image_models_C_all.ipynb  組員 C 一次跑完 BASE、C1–C4
│   ├── isic2024_image_models_D_all.ipynb  組員 D 一次跑完 D1–D4＋不平衡處理比較圖
│   ├── isic2024_image_models_D_all_local.ipynb  組員 D 本機版（已執行，含 BASE、D1–D4 輸出）
│   ├── isic2024_multimodal.ipynb     多模態網路（E4）
│   └── isic2024_submission.ipynb     融合、最終提交（E3）
├── src/
│   ├── config.py           路徑與參數
│   ├── download_data.py    下載資料
│   ├── eda.py              資料分析
│   ├── features.py         特徵、共用的 5 折切分
│   ├── metric.py           官方 pAUC
│   ├── train_lgbm.py       LightGBM
│   ├── train_mlp.py        LR、MLP、消融實驗
│   └── collect_results.py  彙整全組實驗結果
├── figures/                實驗結果圖（A、C、D 各自的圖在 figures/A、C、D）
├── results/                各人的實驗結果 json、全組比較表 summary.md；各組詳細結果在 results/A、C、D
├── report/                 書面報告草稿
└── data/、models/、reports/  執行後產生（不上傳）
```

## 資料來源

- SLICE-3D 資料集，DOI [10.34970/2024-slice-3d](https://doi.org/10.34970/2024-slice-3d)，CC-BY-NC 4.0
- 資料集論文：[Scientific Data, 10.1038/s41597-024-03743-w](https://doi.org/10.1038/s41597-024-03743-w)
