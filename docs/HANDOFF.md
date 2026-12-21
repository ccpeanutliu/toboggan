# M3.5-D3 統一分段文字輸入與停止字串下的推理計數

基準 `6db6aa85b765e61a3b32d7b190e211996f2dc2e5`，分支 `feat/2026-12-21-m35d3`。所有交接產物隨分支提交，不需另套 patch。合併後從 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的變更。

純文字訊息的 content 分段在套用模板前依序用換行串接，參照 vLLM v0.35.0 的 vllm/renderers/chat_utils/chat_message.py 字串格式路徑。非文字或格式錯誤的分段回 400。原本 stop 字串的保留尾端會延後文字解析，使 reasoning 計數可能跨過結束標記。現在依 Qwen 的單一 token 標記追蹤計數邊界，顯示文字仍由既有解析器處理。正式模型與不同 tokenizer 仍需 fixture 對照。

[指定測試與重跑指令](devlog/2026-12-21-m35d3.md)的結果為 `66 passed in 5.63s`。完整 CPU 測試另執行 `python -B -m pytest -p no:cacheprovider -q -rs --tb=short`，結果見 PR。尚缺 M0 正式 fixture，實機 GPU、gateway、27B 與正式效能未驗證。

接續 M3.5-E1，先驗證持續短請求下的 decode 進度及未切分 prefill 的預算語意。
