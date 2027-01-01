# 同一套 API 給不同的用戶端使用

Toboggan 的聊天、純文字補全、模型清單與串流共用 HTTP Bearer 驗證。用戶端可以是反向代理、SDK 或直接送 HTTP 請求的程式。伺服器只辨認一把服務金鑰。使用者身分、配額和分組權限由上游管理。上游應使用獨立的後端金鑰，讓終端使用者的憑證留在上游。

## 啟動與連線

- `python -m engine.server` 預設只聽 `127.0.0.1`。若舊部署依賴省略 `--host` 來接受跨機流量，升級後要明確選擇監聽位址並設定金鑰。
- 只有明確的 `127.0.0.1`、`::1` 可省略金鑰。共用主機上的其他程序也能連回環位址，因此建議正式使用時一律設定。其餘位址包括 `0.0.0.0` 和主機名稱都要求金鑰。
- 在服務程序啟動前，從祕密管理系統注入 `TOBOGGAN_API_KEY`。建議使用至少 32 個隨機位元組編成的 URL-safe 字串。空值、空白、非 ASCII 或不符合 [RFC 6750 第 2.1 節](https://www.rfc-editor.org/rfc/rfc6750#section-2.1) 的值會在載入模型前拒絕啟動。換鑰需更新兩端並重啟服務。
- 此服務本身提供 HTTP。跨機使用 HTTPS，讓同機 TLS 反向代理轉送到回環位址，或使用已加密的內網通道，並限制來源。能讀取 Bearer 金鑰的人就能重用它，避免在 URL、命令列參數、日誌及 Git 中留下金鑰。啟用驗證時會關閉 Uvicorn 的 URL 存取日誌。代理端也應遮蔽認證標頭。

以下示範在 A100 的 Bash 終端以隱藏輸入方式啟動 Muse。已由部署工具注入金鑰時可省略 `read` 和 `export`。先將 `MODEL` 設為本機模型目錄。

```bash
read -r -s -p 'Service key: ' TOBOGGAN_API_KEY
export TOBOGGAN_API_KEY
.venv/bin/python -m engine.server --model "$MODEL" \
  --host 127.0.0.1 --port 8000 --served-model-name muse \
  --max-model-len 8192 --max-num-seqs 1 \
  --enable-auto-tool-choice --tool-call-parser muse
```

服務就緒後，在同機另一個終端測試。前三個請求依序應回 200、401、200。最後一個請求應以伺服器推送事件（SSE）串流回覆，最後送出 `data: [DONE]`。

```bash
read -r -s -p 'Service key: ' TOBOGGAN_API_KEY
base=http://127.0.0.1:8000
curl -i "$base/health"
curl -i "$base/v1/models"
printf 'Authorization: Bearer %s\n' "$TOBOGGAN_API_KEY" |
  curl -i --header @- "$base/v1/models"
printf 'Authorization: Bearer %s\n' "$TOBOGGAN_API_KEY" |
  curl -N --header @- -H 'Content-Type: application/json' "$base/v1/chat/completions" \
    -d '{"model":"muse","messages":[{"role":"user","content":"請用一句話介紹台北。"}],"temperature":0,"max_tokens":256,"stream":true}'
```

## 用戶端約定

在 OpenAI 相容用戶端設定以 `/v1` 結尾的服務網址、相同的 API key、啟動時的模型別名。代理需傳遞單一 `Authorization: Bearer <key>` 標頭，串流請停用代理緩衝。支援範圍見下表。沒有實作 Responses API。

| 端點 | 啟用金鑰後 | 用途 |
| --- | --- | --- |
| `GET /health` | 公開 | 空白回應，健康時 200，引擎不可用時 503 |
| `GET /v1/models` | 需要 | 列出模型別名 |
| `POST /v1/chat/completions` | 需要 | 聊天，含串流及依模型設定的工具呼叫 |
| `POST /v1/completions` | 需要 | 純文字續寫，不套用聊天的公開段落過濾 |
| `GET /metrics` | 需要 | 監控端也要設定 Bearer 標頭 |

啟用驗證後，缺少、錯誤或重複標頭一律回 HTTP 401、`WWW-Authenticate: Bearer` 及 JSON `error`。請在上游檢查後端金鑰、轉送規則及是否重複加入標頭。查詢參數、JSON 欄位及 `X-API-Key` 不作為憑證。

## 嵌入與實驗

環境變數由 CLI 讀取。若自行掛載 ASGI 應用程式，請明確傳入 `build_app(server, api_key=os.environ["TOBOGGAN_API_KEY"])`，省略參數會建立未啟用驗證的應用程式。程序內的模型驗收維持原行為。Muse 同卡比較只在回環位址啟動兩個臨時服務，會從兩個服務與 vLLM 版本查詢的子程序環境排除後端金鑰。請在隔離的測試環境執行。
