# A100 操作指南　試跑成功後，怎麼知道服務真的能用？

## 做了什麼

將[單卡操作指南](../muse-runbook.md)整理成一次從更新程式、準備離線權重到啟動帶金鑰服務的流程，入口放在 README。終端 A 跑驗收與前景服務，終端 B 用真正的 HTTP 連線檢查權限、聊天、串流和監控。公司代理與 vLLM 同卡量測列為後續步驟。這次只修改文件。

## 為什麼這樣做

模型能回答、服務正在監聽、未授權的人無法使用，三件事需要分開確認。單卡驗收最後一步在程序內執行 HTTP 測試，結束時釋放資源。要讓其他程式連線，仍須另外啟動服務。

## 過程中發現的事

舊版單卡指南示範匿名請求，帶金鑰的指令放在另一份文件。啟用驗證後，未帶金鑰讀取模型清單回 401 才符合預期。指南現在先測拒絕再測成功。第二個終端也要取得同一把金鑰。驗收失敗先讀當次報告，保留相同目錄重跑，避免把殘留的結果當成本次通過。

## 怎麼驗證的

Mac、Python 3.12。針對性測試涵蓋驗收中斷與續跑、模型清單、同卡量測工具、CLI、金鑰和 Muse API。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q --tb=short tests/unit/test_muse_{verify,preflight,pair}.py tests/server/test_auth.py tests/server/test_cli.py tests/server/test_muse_api.py
python - <<'PY'
import re, subprocess
from pathlib import Path

blocks = re.findall(r"```bash\n(.*?)```", Path("docs/muse-runbook.md").read_text(), re.S)
for block in blocks:
    subprocess.run(["bash", "-n"], input=block, text=True, check=True)
print(len(blocks))
PY
git diff --check
```

89 項測試通過，指南 15 個 Bash 區塊通過語法檢查。另在本機使用隨機測試金鑰與微型 Qwen CPU 服務，改用臨時回環連接埠、替換模型路徑及模型專用參數，按指南第 6 步實際執行 curl。健康檢查、匿名模型清單、帶金鑰模型清單、聊天、串流、監控依序回 200、401、200、200、200、200。核對了模型別名、用量、串流結尾和監控指標。這些結果只驗證操作範例與共用 HTTP 介面。

## 還沒做與下一步

仍須在分配的 A100 80 GB 上依指南使用正式 Muse Glimmer 1.5 30B 權重進行數值及服務驗收。沒有啟動公司代理、對外服務或 vLLM。切換流量前仍需驗證同卡效能與回退程序。
