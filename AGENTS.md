# AGENTS.md：llm-engine

開始工作前先讀這份文件、[docs/status.md](docs/status.md)，以及 [docs/devlog/](docs/devlog/) 最新的一篇。完整計畫在 Claude Docs：[自製 LLM Inference Engine 實作計畫](https://claude.ai/artifact/4x4y1HqYuDinzEp8Z8PXg6)。下面的規則摘自計畫第 11 節，加上 owner 在 2026-12-09 給的指示。

## Owner 的指示

- **每做完一個部分，在 `docs/devlog/` 留一篇開發日誌**，寫給之後接手的人看。格式見 [docs/devlog/README.md](docs/devlog/README.md)。
- 這個專案不走 Trello，照計畫直接實作。
- **2026-12-09：先用替身模型開始 M1，GPU 上的驗證之後補。** Qwen3.5-0.8B 與 Qwen3.8-27B 是同一個架構（`model_type: qwen3_5`），可以在 Mac 的 CPU 上產生真實權重的 golden。所以 M1 先對它的 golden 開發，不等 GPU 環境的 gap report。27B 的 golden、gap report 與 GPU 上的驗收仍然要補，補上之前 M1 不算完成。設定檔是 `configs/proxy.qwen3_5_0_8b.toml`。

## 工作規則

1. **先找 reference，不要自己推導。** 架構細節從 transformers 或 vLLM 的實作移植，在 docstring 記下來源檔案與版本。計畫第 2 節的規格表只是導覽；和 `config.json` 或 reference 程式碼衝突時，以後者為準。
2. **Reference kernel 優先。** 每個 op 先寫純 PyTorch 版並通過測試，才寫加速版。加速版必須附等價測試。
3. **沒有驗收就沒有完成。** 每一條驗收都要有可重跑的指令，並把指令與輸出寫進開發日誌。
4. **沒有 GPU 時不要假裝有。** 開發機是 MacBook Air M4。用 tiny-config 在 CPU 上驗證邏輯，需要 GPU 的測試標 `@pytest.mark.gpu`。沒有實際跑過的 GPU 結果與效能數字，一律寫「未驗證」。MPS 不作為任何驗收的依據。
5. **不確定就停下來記錄。** Reference 裡找不到答案的細節寫進 [docs/open-questions.md](docs/open-questions.md) 並回報，不要猜。
6. **不擴大範圍。** 不加計畫非目標清單裡的功能，不為假想中的未來模型預留抽象。
7. **小步前進。** 一次做一件事，做完時測試與 lint 全綠，並更新 `docs/status.md`。
8. **授權。** 從其他專案複製程式碼前先確認 license，保留原始版權聲明，記錄在 `THIRD_PARTY.md`。
9. **依賴固定版本。** `pyproject.toml` 裡全部 pin。升版單獨做，並重跑 golden。
10. **從 M0 開始。** gap report 與 golden 存在之前，不寫 engine 程式碼。例外見上方 owner 在 2026-12-09 的指示：Qwen3.8 架構的 M1 可以先對替身模型的 golden 開發。

## 開發環境的限制

- 不要在 Mac 上下載 27B 或 35B 的權重。
- 核心依賴必須能在 macOS arm64 安裝。只支援 Linux 加 NVIDIA GPU 的套件放進 `gpu` extra，並延遲 import。
- GPU 環境網路隔離、沒有 git。程式碼用 `make bundle` 打包送進去，結果以 `reports/` 的報告檔帶回來。流程見 [docs/m0-runbook.md](docs/m0-runbook.md)。
- 執行時不從任何網路位置下載。權重、golden、tokenizer 的路徑全部由設定檔指定。

## 指令

```bash
make test
```

```bash
make lint
```

```bash
make format
```

commit、push 之前先取得 owner 同意。
