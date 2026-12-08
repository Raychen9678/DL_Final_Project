# results：實驗結果

**只想看全組比較 → 打開 [summary.md](summary.md)**（全部實驗的分數、跟 BASE 差多少、5 折贏幾折、各變因最好的設定）。

## 這個資料夾放什麼

| 檔案／資料夾 | 內容 |
|---|---|
| `summary.md` | 全組比較表，由 `src/collect_results.py` 自動產生，不要手改 |
| `exp_BASE.json` | 全組共同基準 BASE（EfficientNet-B0）的分數 |
| `exp_A1.json`…`exp_E4.json` | 每個實驗一個檔：整體 OOF pAUC、5 折各自的 pAUC、改了什麼設定 |
| `A/` `C/` `D/` `E/` | 各組員的詳細結果：每個 epoch 的訓練紀錄（`history_*.csv`）、自己的比較表、說明（README） |

B 的結果還沒上傳，所以還沒有 `B/` 和 `exp_B*.json`。

## 怎麼更新

組員跑完實驗後，把 Kaggle 版本頁 Output 裡的 `exp_XX.json` 放進這個資料夾，再執行

```bash
python src/collect_results.py
```

就會重新產生 `summary.md`。兩種特殊情況程式會自動處理，不用手改：

- **D 在本機跑**：本機的 BASE 是 0.1463，跟 Kaggle 的 0.1379 不同，所以 D1–D4 跟 D 自己的 BASE（`D/exp_BASE_D本機.json`）比。
- **E3 沒有 json**：E3 的分數從 `E/fusion_results.csv` 讀，只有整體分數，沒有 5 折各自的分數。
