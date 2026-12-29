# AGENTS.md：toboggan

## 接手與交班

1. 開始前先讀本檔、[現行目標](docs/CONTEXT.md)、[本輪交接](docs/HANDOFF.md)、[里程碑](docs/status.md) 與[日誌索引](docs/devlog/README.md)最上面的一篇。按任務查閱[原始計畫](docs/PLAN.md)與[未決問題](docs/open-questions.md)。較新的 owner 決策見[決策紀錄](docs/decisions/README.md)。
2. 執行 `git status --short --branch`、`git rev-parse HEAD` 和 `git worktree list`。確認分支、基準和本機變更。若與交接有差異，先比對相關檔案，保留未提交工作。不要為了符合交接而重設工作目錄。
3. 接續時先說明目標、已完成的證據和下一步。多人協作時每個寫入者使用各自的分支與 worktree，標明責任範圍。協調者複核結果並統一更新交接。外部 agent 尚未回報時，明確標記未驗證。
4. 換機或結束一段實作時，更新 `docs/HANDOFF.md`，寫下基準 SHA、工作分支、已做事項、未同步變更、重跑指令、實測結果、阻礙與下一步。長期決策才更新 `docs/CONTEXT.md` 和 `docs/decisions/`。唯讀審查以對話交付同樣的摘要，勿擅自改檔。
5. 交接文件會公開。不要放入憑證、主機位址、個人絕對路徑、內部清單或對話逐字稿。只有實際推到共用分支的檔案能透過 Git 換機接手。每次 commit、push 仍遵循本檔的 owner 授權規則。

## Owner 的指示

- **每做完一個部分，在 `docs/devlog/` 留一篇開發日誌**，寫給之後接手的人看。格式見 [docs/devlog/README.md](docs/devlog/README.md)。
- **每完成一個開發階段，都要在 owner 本機留下可離線操作的互動式 artifact，禁止加入 Git 或 commit。** 依該階段的開發日誌，在 Mac 主工作目錄的 `work/explainer/stages/` 新增獨立 HTML 並更新 `index.html`。即使在 WSL 或其他 worktree 開發，也要回到這個本機導覽補齊。用不熟悉 LLM 或機器學習的軟體工程師能理解的繁體中文，透過簡單操作說明改了什麼、為什麼，以及結果與限制。區分實測與示例，附上來源日誌。交付前驗證互動與連結，用 `git check-ignore` 和 `git ls-files` 確認頁面、素材及原始量測檔均已忽略且未追蹤。開發日誌仍照上一條規定撰寫。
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
