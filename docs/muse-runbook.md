# Muse Glimmer 1.5 30B 單卡文字服務

使用已備妥專案依賴的 Linux 環境，單張 A100 80 GB，先確認排程器已分配給自己的卡。只讀本機模型路徑，不需要連外、容器或重新安裝。以核准的離線管道提供 [固定快照](M5-MUSE.md) 中 [清單](../configs/muse.sha256) 的 7 個非權重檔與 12 片 BF16 權重。預檢須讀完所有分片，需預留本機磁碟讀取時間。

## 啟動

```bash
.venv/bin/python -m engine.server --model /models/Muse-Glimmer-1.5-30B \
  --host 127.0.0.1 --port 8000 --served-model-name muse \
  --max-model-len 8192 --max-num-seqs 1 \
  --enable-auto-tool-choice --tool-call-parser muse
```

啟動會檢查固定版本與分片摘要，保留 CUDA 暫存空間並檢查要求的快取容量。先用 1 筆，再測 2、4、8 筆。上限 8,192 含輸入及輸出。容量試算不保證真機不會耗盡記憶體。正式權重限預設 profile、原生 BF16 CUDA，不能沿用 Qwen 的 parser 或 sm89 加速選項。

## 本機檢查

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -N -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/chat/completions \
  -d '{"model":"muse","messages":[{"role":"user","content":"請用一句話介紹台北。"}],"temperature":0,"reasoning_effort":"low","max_tokens":256,"stream":true}'
```

聊天請用 `/v1/chat/completions`。它只顯示公開段落，私人思考不回傳。若輸出長度在公開回答前就耗盡，請檢查結束原因和剩餘長度。工具只回傳已解析的呼叫，支援 auto 和 none。應用端需自行授權及執行，再以 tool_call_id 回填。對數字與字串有歧義的參數請在 schema 明列單一型別。純文字補全 `/v1/completions` 直接回傳續寫內容，沒有聊天的收件人過濾，勿作聊天介面。測試資料與私有報告留在本機。

目前 CPU 測試驗證介面行為。正式 30B 輸出、A100 速度及與 vLLM 的相容性仍待實測。
