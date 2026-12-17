# 2026-12-17 · 跨機交接與共用專案上下文

## 範圍與理由

Windows worktree 中未提交的審查結果和被忽略的角色檔不會出現在 Mac 的 clone。將[長期目標](../CONTEXT.md)、[當前交接](../HANDOFF.md)與[決策](../decisions/README.md)分開維護，讓不同工具都從 repo 接手。根目錄三個 Agent 入口指向同一套工作規則。README 和原始計畫標示已變更的目標。

## 發現

第一輪審查的基準為 `648ee5565fa4120219daad38cd78435f97867b90`。加入文件後 HEAD 會更新，判斷可否比較時應檢查實際程式差異。保留[歷史快照](../audit/CONTEXT.md)及[原始證據](../audit/evidence.txt)，不要求另一台機器已有任何 Windows 端的路徑、對話、未推送分支或暫存檔。

## 驗證

在 Windows 的獨立 checkout 套入本次文件和重現程式，以[審查日誌中的指令及環境](2026-12-17-architecture-audit.md)重跑。五項現象均可重現，選定 pytest 為 34 passed，Ruff 檢查與格式通過。計時可隨系統負載波動。未執行完整 pytest、Mac 端驗證或正式 GPU 測試。

## 下一步

在 Mac 的 `main` 取得此提交後，依[交接單](../HANDOFF.md)先檢查缺少 DONE 的串流，再完成其他四項複核。此提交未變更 engine、測試套件、模型權重或依賴。
