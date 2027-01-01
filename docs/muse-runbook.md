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

下列本機檢查假設未設定金鑰。要接上游代理或在共用主機使用，請先讀[金鑰設定及帶認證的測試指令](server-auth.md)。設好 `TOBOGGAN_API_KEY` 後，除 `GET /health` 外所有請求都要帶 Bearer 標頭。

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

## 同卡比較 Toboggan 與 vLLM

先確認有核准且支援此模型、接受下列參數的 vLLM 環境。沿用原本的專案 Python，只在啟動對照服務時呼叫另一個環境的 vLLM。兩者共用分配到的同一張 A100，不同服務不會同時啟動。需要 uv、nvidia-smi、CUDA、Linux 程序群組及本機回環連線。不要在有其他工作負載的卡上量測。

```bash
.venv/bin/python -m tools.bench.muse \
  --model-dir /models/Muse-Glimmer-1.5-30B \
  --vllm /path/to/approved-vllm/bin/vllm \
  --concurrency 8 --rounds 3 --work-dir work/muse-pair
```

這條指令會先跑上一節的 K 驗收，重用通過檢查的同版結果。只有驗收通過後才進入效能比較。沒有 vLLM 時請改用第一節的 K 指令。每次量測指定新的空目錄，驗收紀錄使用同層的 verify-muse。若中斷或 vLLM 版本不支援模型或旗標，保留已產生的報告和各輪日誌。處理原因後換一個空目錄重跑，不將不同設定的資料拼在一起。

兩個服務都只在 127.0.0.1 的臨時連接埠提供服務。固定單卡 BF16、8,192 總長、停用前綴重用、同一服務別名、相同的輸入編號及到達時刻。用 `/v1/completions` 送入已套好官方模板的編號，排除兩台服務各自套模板的差異。每個服務每輪啟動一次，先檢查健康與模型，再用獨立短題暖機。先後順序逐輪互換，確認前一組程序離開後才進下一次。若任一服務起不來，查該輪的 .log，請勿回退到其他模型作比較。

| 流量 | 每輪每個引擎的 8 筆請求 | 目的 |
| --- | --- | --- |
| Chatbot | 0 至 800 毫秒依序抵達，含中文、多輪與工具結果 | 短對話排隊時的第一段等待 |
| RAG | 兩種長文輪替，每 75 毫秒來一筆，共 19,196 個輸入編號 | 較長前文的讀入和生成 |
| Batch | 同時抵達，固定 8 種題目 | 大量工作一起到達時的吞吐 |

均為固定題組的合成排程，每題強制 64 個輸出，溫度為零，並非線上流量實錄。可以另用 1、2 或 4 筆並行做獨立實驗。每筆延遲從排定的到達時間開始算，包含客戶端佇列。TTFT 以第一則有 choice 的串流事件估計，另報第一段非空文字時間。TPOT 以第一和最後一個 choice 的時間差除以輸出數減一估計。合併成一包時無法可靠估算該值。

在 comparison.json 先看 status、各輪與各請求記錄，再看 comparison.workloads。服務啟動含各自載入與預檢時間，暖機分列，不混入穩態吞吐。peak_mib 是每 0.5 秒抽樣的整張卡已用顯存，可能漏掉短暫尖峰。輸出雜湊比較的是可見文字，不能替代 K 的逐編號比對。冷啟動不保證作業系統檔案快取為空。

- 未完成、缺列、失敗請求或統計對不起來時，該次不能通過。
- output_mismatch 表示輸出不相符。slower 表示有測量指標落後。undecided 表示缺可靠樣本或波動重疊，請增加輪數再測。
- meets_baseline 只代表這些設定下通過比較，沒有自動切換流量的授權。還要看 [Roadmap](ROADMAP.md) 的穩定性與回退條件。

## 本機運算實驗

在 B 的微型答案產生後執行 `python -m tools.bench.muse_decode --golden work/muse-golden`。只有一個查詢而且提供的鍵都在可見範圍內，才可以略過遮罩。保留預設參考路徑，選用版本僅由實驗入口啟用，不會改動服務預設。這是 CPU 單一運算比較，沒有使用 vLLM。
