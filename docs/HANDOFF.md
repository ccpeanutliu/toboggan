# M4-J　把分段注意力、GDN 與解碼圖接到服務

本次整合分支 `feat/m4-j-serving`，基準 `f8fc048e5c7190abde8f7c407f94f1e03e3b0f33`。接手先確認遠端 main 與工作目錄。較早階段的量測與範圍見[里程碑](status.md#m4-效能)及[開發日誌](devlog/README.md)。

[M4-J](devlog/2026-12-29-m4j-serving-kernels.md) 新增 sm89 BF16 的選用服務設定。128 個新 token 搭配 512 個快取 token，注意力單項中位數從 221.7 降到 96.2 μs。加速組逐層 6/6、混批 18/18、HTTP 4/4。

完整驗收、執行指令與限制見上方日誌。Mac 主工作目錄的離線互動頁在 `work/explainer/stages/m4-j.html`，原始量測和頁面均留在 Git 忽略區。程式、測試與文件由本次 PR 整合，WSL 驗收使用獨立工作目錄。沒有透過 Git 傳送模型或私有量測資料。

接下來固定三種 HTTP 工作負載，按相同請求比較服務。目標機的加速核心選擇、27B M1/M2 與 vLLM 對照仍未驗證。
