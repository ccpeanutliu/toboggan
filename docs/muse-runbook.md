# Muse Glimmer 1.5 30B 單卡文字服務

使用已備妥專案依賴的 Linux 環境，單張 A100 80 GB，先確認排程器已分配給自己的卡。只讀本機模型路徑，不需要連外、容器或重新安裝。以核准的離線管道提供 [固定快照](M5-MUSE.md) 中 [清單](../configs/muse.sha256) 的 7 個非權重檔與 12 片 BF16 權重。預檢須讀完所有分片，需預留本機磁碟讀取時間。

## 一次執行單卡驗收

先預留至少 8 GiB 工作磁碟空間，確認只有排程分配的一張 A100 80 GB 可見。同一工作目錄一次只執行一份。從專案或解開的 bundle 根目錄執行，替換成已核准的模型路徑。

```bash
.venv/bin/python -m tools.verify_muse --model-dir /models/Muse-Glimmer-1.5-30B
```

每次重查 GPU、套件、單卡 BF16 和 12 片實體權重。沿用既有 `tools.check_gpu` 的 `uv pip check --offline`，需要 uv 在 PATH，不做安裝。其餘四步各用獨立程序，結束時釋放 GPU 記憶體。

1. HF reference 先跑單題再跑其餘 19 題，保留每層讀入結果、最後位置分數、生成編號及前兩名差距。
2. Toboggan compare 對同 20 題逐層核對，BF16 相對誤差必須小於 0.01。每個生成編號都要相同，直到停止符或 256 步。近似同分仍計入失敗。
3. Batch 在 2、4、8 筆並行各跑 18 題正反序與長短交錯。每題強制 64 步與單跑比對。
4. HTTP 在程序內呼叫真正的 ASGI 服務與模型，驗證健康狀態、別名、公開回覆、串流、用量、8,191 加 1 的邊界及超長拒絕。這步不測外部網路。

預設寫入 `work/verify-muse/report.json`。檢查 status、current、last_success 和各步退出碼。四步同名的 JSON 保存原始結果與顯存，失敗時查看對應 log。步驟執行中每 30 秒印出進度。中斷後重跑原指令，會核對程式、版本、硬體、輸入和輸出摘要。從失敗或失效的步驟開始重跑，包含該步全部題目。用 `--fresh` 全部重做。可用 `--work-dir` 指定獨立空間。原始紀錄、權重、內部路徑都不應提交。通過僅代表此版單卡驗收通過，仍須對照 vLLM 與驗證上線回退。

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
