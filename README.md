# toboggan

名字取自企鵝把肚子貼在冰上滑行（tobogganing），比用腳走快得多。

只支援指定模型的 LLM inference engine。優先開發 Qwen3.8-27B，第二個模型為 Meta Muse Glimmer 1.5 30B，先做純文字推論。DeepSeek 後移並保留研究。目標硬體是 A100、H100、H200。對外行為與 vLLM 相容，達標後在這些模型上取代 vLLM。

換機或開新對話時，先讀 [AGENTS.md](AGENTS.md)、[現行目標](docs/CONTEXT.md)和[本輪交接](docs/HANDOFF.md)。[原始計畫](docs/PLAN.md)保留早期設計，後續調整見[決策紀錄](docs/decisions/README.md)。

**[A100 80 GB 操作指南｜從更新 main、驗證 Muse Glimmer 1.5 30B 到啟動帶金鑰的 API](docs/muse-runbook.md)**

[現行 Roadmap](docs/ROADMAP.md) · [M7 結果](docs/M7.md) · [量化、分工與搬移驗證](docs/m7-runbook.md) · [M6 結果](docs/M6.md) · [快取與草稿驗證](docs/m6-runbook.md) · [M5 Muse 分階段計畫](docs/M5-MUSE.md) · [DeepSeek 研究交接](docs/ROADMAP.md#deepseek-從哪裡接回)

[HTTP API 與服務金鑰](docs/server-auth.md) · 服務預設只聽 `127.0.0.1`。對外監聽前請設定 `TOBOGGAN_API_KEY`，跨機連線請使用 TLS。

## 目前進度

M0（基準與缺口實測）的腳本已經寫完，並在 Mac 上用 tiny-config 模型與假 server 驗證過整條流程。操作者回報 A100 環境檢查通過。正式 Qwen 27B Golden、gap report 與 vLLM 基準待驗證，見[單卡說明](docs/hardware.md)。

M1（單一 sequence 的正確 forward）依 owner 的決定先對替身模型 Qwen3.5-0.8B 開發：它和 Qwen3.8-27B 同架構，可以在 Mac 的 CPU 上產生真實權重的 golden。engine 的 reference 實作在 `engine/`，逐層比對工具是 `tools/layerdiff`。M2（engine loop：Scheduler、paged KV 與 GDN state 雙 cache、Sampler）的邏輯與不變性已在 CPU 上驗證。M3 的 OpenAI 相容 server 在 `engine/server/`，以 `python -m engine.server --model <目錄> --max-model-len 8k` 啟動，flag 名稱照 `vllm serve`。各 milestone 的狀態見 [docs/status.md](docs/status.md)。

## 怎麼開始

```bash
uv sync
```

```bash
make test
```

```bash
make lint
```

測試全部在 CPU 上跑，不需要 GPU，也不會連網路。需要 GPU 的測試之後會標 `@pytest.mark.gpu`，預設不執行。

## 目錄

| 路徑 | 內容 |
| --- | --- |
| `engine/` | Engine 本體。目前有 kernel registry 與 reference kernel、Qwen3.8 的 model file、safetensors loader、M1 用的單一 sequence cache、tokenizer；M2 的 CacheManager、Scheduler、Sampler、engine loop；M3 的 HTTP server（`engine/server/`） |
| `tools/layerdiff/` | 逐層比對 engine 與 golden，指出第一個超過容忍值的層 |
| `tools/golden/` | 用 HF transformers 產生 reference 輸出：每層 hidden state、logits、greedy 輸出 |
| `tools/bench/` | 固定 workload 的效能基準，可以打 vLLM 也可以打本引擎 |
| `tools/record/` | 錄下 vLLM 對一組標準 request 的 response，當作相容性 fixture |
| `tools/accept/` | GPU 環境裡的驗收流程：preflight、逐項執行、產生報告 |
| `tools/bundle.py` | 產生送進 GPU 環境的程式碼包 |
| `accept.sh` | 驗收的入口（在環境包的容器裡，或有 Python 3.12 的主機上） |
| `run-in-env.sh` | GPU 環境裡在主機上執行的入口：把路徑掛好，在環境包的容器裡跑 `accept.sh` |
| `env/` | 環境包（Docker image）的 Dockerfile 與建置腳本 |
| `configs/` | 設定檔範例。路徑全部寫在設定檔，程式裡沒有寫死的路徑 |
| `tests/tiny/` | tiny-config 模型的測試 |
| `tests/server/` | server、parser、CLI 的測試 |
| `tests/conformance/` | 用 M0 錄的 vLLM fixture 比對本引擎的 response（fixture 還沒有） |
| `tests/unit/` | kernel、loader、工具與流程的測試 |
| `tests/support/` | tiny 模型的建立方式、測試用的假 OpenAI server |
| `reports/` | 從 GPU 環境帶出來的報告 |
| `docs/` | 狀態、未決問題、執行手冊、開發日誌 |

## 文件

- [docs/m0-runbook.md](docs/m0-runbook.md)：怎麼把 M0 送進 GPU 環境執行、帶出什麼、帶出來之後做什麼。
- [docs/status.md](docs/status.md)：各 milestone 的狀態與驗收指令。
- [docs/open-questions.md](docs/open-questions.md)：從 reference 查到的答案，以及還沒有答案的問題。
- [docs/gap-report.md](docs/gap-report.md)：vLLM 在各 GPU 上的實際狀況。由報告產生，目前還沒有資料。
- [docs/devlog/](docs/devlog/)：開發日誌。每做完一個部分寫一篇。
- [AGENTS.md](AGENTS.md)：工作規則。
