# Toboggan 現行目標

最後確認於 2027-01-03。這裡只記跨工作階段仍成立的目標與限制。想知道上次做到哪裡，請讀 [HANDOFF.md](HANDOFF.md)。

## 要交付的服務

Toboggan 只支援選定的 LLM 架構。第一優先是可維護、可回退的正式推論服務。相容 vLLM 的對外行為，保留 vLLM 作為效能基準與回退選項。用模型官方程式或 Hugging Face reference 驗數值，研究 vLLM 的服務與排程、SGLang 的前綴重用與狀態管理。

| 主題 | 現行決策 |
| --- | --- |
| 第一模型 | Qwen3.8-27B。先用同架構的 Qwen3.5-0.8B 進行 CPU 開發與比對 |
| 第二模型 | [Muse Glimmer 1.5 30B](decisions/0002-muse-before-deepseek.md)，先純文字。DeepSeek 後移，Qwen4 暫緩，兩者均保留既有研究及測試 |
| 工作負載 | Chatbot、RAG、Batch Inference 分開驗收 |
| 正式門檻 | 在對等條件下至少追平 vLLM。較高吞吐與較低延遲才是進步。先驗正確性、成功率與相容性，再比較效能 |
| 開發與驗收 | Mac M4 做 CPU reference，Windows WSL2 做本機 CUDA 檢查。A100、H100、H200 依[離線流程](m0-runbook.md)執行。未實測的硬體結果標為未驗證 |

## 接手時如何判斷

- [M7 大模型基礎設施](M7.md) 本機開發收尾。量化未過篩選，CPU 多程序、單卡分組和搬移限離線實驗，服務預設不變。原 M7 上線工程獨立保留。正式 DeepSeek 推論仍待權重、硬體與後續核准。

- [M6 減少重複運算](M6.md) 本機開發收尾。BF16 快取限完整相同提示，MTP 限離線實驗。M5 正式驗收後再用[M6 指南](m6-runbook.md)檢查快取和混批。
- 以 [Roadmap](ROADMAP.md) 為準。[M5 執行計畫](M5-MUSE.md)已核准，包含限定的微型模型開發例外。原 DeepSeek M5-A 是歷史研究，不計入 Muse 進度。

- [AGENTS.md](../AGENTS.md) 定義工作規則。M0 的 gap report 與 golden 仍是正式里程碑的前置條件。M1 可先對 0.8B 替身模型工作，不能把替身結果算作 27B 驗收。
- [決策紀錄](decisions/README.md) 解釋已確認的變更。與[原始計畫](PLAN.md)重疊時，以最新確認的決策為準。[未決問題](open-questions.md)保留尚缺的資料，審查建議需與已核定的要求分開。
- [狀態](status.md)追蹤各里程碑，[開發日誌](devlog/README.md)保留歷史證據，[交接](HANDOFF.md)只保留目前接續點。審查快照與本機忽略檔案不作為日後的共同進度來源。
- 預計由 Codex 規劃及整合，Claude Code 和 Gemini 可分工複核。每次工作以當次指派為準。單一 Agent 也能依 repo 文件獨立接手，無須先恢復另一台機器的對話或終端。
