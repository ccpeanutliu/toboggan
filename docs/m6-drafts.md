# M6-G　誰能替主模型先猜下一段？

假設主模型已經確定「天氣」，草稿先猜「很、好、。」。主模型認同「很」，但接著選「冷」，就只交出「很、冷」。後面的句號作廢，草稿改錯後留下的內部狀態也要丟掉。這個限制讓使用者看到的文字和逐步取最高分的結果一致。要實際加速，整批檢查和回復的總時間還得比逐步計算短。

## 可以用哪些權重？

| 來源 | 此次證據 | 還缺什麼 |
| --- | --- | --- |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 本機 1 個分片的 488 個張量檔頭，含 15 個 BF16 `mtp.*`。設定宣告 1 層，形狀吻合。輸出與輸入共用詞表權重。 | 草稿數值與正式驗證流程 |
| [Qwen3.8-27B 設定](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) | 同一模型家族，宣告 1 層。[官方索引](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/model.safetensors.index.json)列出同名 15 個張量，集中在第 18 個分片。輸出另用 `lm_head.weight`。 | 本機未下載 27B，檔頭、權重內容和數值均待核對 |
| [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 固定版本 `4bc2b405` 主模型索引 12 個分片、1,436 個張量，沒有 `mtp.*`。Meta 另發行 [1.5 BF16 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)，採 DFlash2。 | 本機只有主模型 metadata。尚未核對 1.5 assistant 的設定、權重、候選選擇及特徵對齊 |

本機 Transformers 5.27.0 的 `models/qwen3_5/modeling_qwen3_5.py` 忽略 `^mtp.*`。Toboggan 的主模型載入器也明確跳過這些權重。所以成功載入主模型並不能證明草稿可用。同版 Transformers 雖有 `MuseGlimmerAssistantModel`，[文件範例](https://huggingface.co/docs/transformers/main/model_doc/muse_glimmer_assistant)採用舊版 Muse Glimmer 30B 的 DFlash，不能直接推定支援 1.5 的 DFlash2。

## 離線重跑

從 repo 根目錄執行。後兩行的環境變數指向各自的本機模型目錄。只有設定與索引時也可以盤點。

```bash
python -B -m tools.m6.draft_probe --model-dir ~/models/Qwen3.5-0.8B --output work/qwen-draft.json
python -B -m tools.m6.draft_probe --model-dir "$QWEN_27B_DIR" --output work/qwen27-draft.json
python -B -m tools.m6.draft_probe --model-dir "$MUSE_DIR" --output work/muse-draft.json
python -B -m pytest -q tests/unit/test_m6_draft_probe.py
```

工具只讀 `config.json`、可選的 `model.safetensors.index.json` 及本機 safetensors 檔頭。不下載、不讀取張量值。輸出 `runtime_verified` 固定為 false。結束碼 0 表示已完成盤點，請另讀 `status`。

- `config_only`、`index_only`、`partial_inventory` 分別表示只有設定、只有設定和索引、或尚缺部分分片。
- `draft_headers_match` 表示支援的單層 Qwen 格式中，MTP、嵌入和所需輸出頭的名稱、形狀及 BF16 一致。它沒有驗整個主模型、版本雜湊或權重內容。
- `incompatible_inventory` 表示缺必要名稱、有多餘 MTP 名稱或檔頭不符。`unsupported_layout` 表示未實作相應格式的檢查。檔案損壞、重複或分片清單矛盾會使指令失敗。
- `separate_assistant_required` 提醒 Muse 1.5 另備 assistant。此工具不驗證 assistant 配對。

## 後續怎麼做

1. **H1 先驗主模型的判決。** 只支援 greedy，測全收、首個分歧、部分接受、EOS 和長度上限。已確定的最後一個 token 搭配候選送入主模型，從第一個分歧起捨棄後續猜測，再交出主模型選的 token。全收時也只能在額度內多交一個。全域 KV、Muse 局部環與 Qwen GDN 必須一併回到正確位置。若多 token 計算在邊界改變選擇，必須回退並保留失敗案例。
2. **可獨立測試不需額外權重的 prompt lookup。** 參考 Transformers 5.27.0 `generation/candidate_generator.py` 的 `PromptLookupCandidateGenerator`。只查本請求已確定的 token，從最長的末尾片段往短找，取較早出現處的後續至多 3 個 token。找不到就正常解碼。這可以測重複文件與零命中時的成本，成績與 MTP 分列。
3. **H2 保留真正的多 token 預測（MTP）目標。** 先用 0.8B，在 [vLLM v0.20.0 的 proposer](https://docs.vllm.ai/en/v0.20.0/api/vllm/v1/spec_decode/eagle/) 對照 token 與位置。位置 i 取主模型該位置的隱向量及下一個已知 token 的嵌入。按 [Qwen3.5 MTP](https://github.com/vllm-project/vllm/blob/v0.20.0/vllm/model_executor/models/qwen3_5_mtp.py) 分別正規化，依嵌入、隱向量順序串接，投影回模型寬度，經完整注意力層與最終正規化，再共用主模型輸出頭。草稿有自己的 KV。先驗單步，接著最多 3 步，拒絕時不能把草稿的狀態帶進新的分支。
4. **H3 分別算帳。** 將主模型單獨解碼、prompt lookup、MTP 分開，列出實際提出和接受的 token 數、草稿和回復時間、端到端速度及記憶體。0.8B 上的結果不代表正式 27B 或 Muse 30B。
