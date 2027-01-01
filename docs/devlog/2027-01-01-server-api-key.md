# API 金鑰　誰可以把請求送進模型？

## 做了什麼

代理把聊天問題交給 Toboggan，伺服器再把問題轉成編號、排隊並使用模型運算。以前只要能連到服務，就能使用這些資源。現在不同的代理或程式都能透過同一個 `Authorization: Bearer <key>` 標頭，帶一把後端服務金鑰。

CLI 預設由監聽所有介面改為只聽 `127.0.0.1`。只有 `127.0.0.1` 和 `::1` 可以省略金鑰。設定環境變數 `TOBOGGAN_API_KEY` 後，本機也要驗證。唯一的公開入口是 `GET /health`。監控、模型清單、聊天與純文字補全都要帶金鑰。啟動、換鑰及測試指令見[服務操作說明](../server-auth.md)。

## 為什麼這樣做

認證放在共用的網頁服務介面（ASGI）入口。先驗標頭，成功才讀請求內容。缺少、錯誤或重複憑證都回 401 和 `WWW-Authenticate: Bearer`。這樣不必每條路由各寫一份，也不必為不同的代理修改模型。健康探測仍可拿到不含內容的 200 或 503。

`engine/server/auth.py` 依 [RFC 6750](https://www.rfc-editor.org/rfc/rfc6750#section-2.1) 處理 Bearer 格式，以 `compare_digest` 比對固定長度的摘要。沿用原本的非同步收發，避免緩衝串流或吞掉斷線通知。金鑰不放在 CLI 參數，啟用時停用可能記下完整網址的 Uvicorn 存取日誌。跨機仍須以 TLS 保護傳輸。

## 過程中發現的事

先前同卡效能比較會複製父程序的環境。若直接沿用設定，匿名探測模型清單會收到 401，還會把服務金鑰交給外部 vLLM 執行檔。現在 `tools/bench/muse.py` 為兩個回環測試服務和版本查詢移除這把金鑰，父程序不變。測試環境要與對外服務隔離。

## 怎麼驗證的

Mac CPU，Python 3.12。第一條使用微型模型與測試替身，其中一項實際啟動 Uvicorn，透過回環連線送出請求。其餘包含程序內 HTTP 測試、設定錯誤及效能工具的子程序環境檢查。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/server/test_auth.py tests/server/test_cli.py tests/server/test_muse_api.py tests/unit/test_muse_pair.py --tb=short
python -m pytest -v -rs --tb=short --durations=5
ruff check .
ruff format --check .
git diff --check
```

針對性測試 62 項通過。沒帶金鑰時連格式錯誤的聊天請求也先回 401，且未讀取本文。同樣的錯誤請求帶對金鑰才進入格式檢查，回 400。合法請求完成一般回覆與串流，最後收到 `[DONE]`。微型 Muse 在開啟或關閉驗證時都測了逾時與串流斷線，請求取消後快取均歸還。Ruff 檢查與格式通過。

## 還沒做與下一步

這把金鑰區分的是有權連線的上游服務。個別使用者的身分、用量配額與請求權限仍由上游處理。未部署，未連接公司代理，未在 A100 上實測正式 30B。下一步要先通過模型驗收，再用測試金鑰核對跨機加密連線、錯誤碼與串流。
