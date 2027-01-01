# AGENTS.md：toboggan

## 接手與交班

1. 開始前先讀本檔、[現行目標](docs/CONTEXT.md)、[本輪交接](docs/HANDOFF.md)、[里程碑](docs/status.md) 與[日誌索引](docs/devlog/README.md)最上面的一篇。按任務查閱[原始計畫](docs/PLAN.md)與[未決問題](docs/open-questions.md)。較新的 owner 決策見[決策紀錄](docs/decisions/README.md)。
2. 執行 `git status --short --branch`、`git rev-parse HEAD` 和 `git worktree list`。確認分支、基準和本機變更。若與交接有差異，先比對相關檔案，保留未提交工作。不要為了符合交接而重設工作目錄。
3. 接續時先說明目標、已完成的證據和下一步。多人協作時每個寫入者使用各自的分支與 worktree，標明責任範圍。協調者複核結果並統一更新交接。外部 agent 尚未回報時，明確標記未驗證。
4. 換機或結束一段實作時，更新 `docs/HANDOFF.md`，寫下基準 SHA、工作分支、已做事項、未同步變更、重跑指令、實測結果、阻礙與下一步。長期決策才更新 `docs/CONTEXT.md` 和 `docs/decisions/`。唯讀審查以對話交付同樣的摘要，勿擅自改檔。
5. 交接文件會公開。不要放入憑證、主機位址、個人絕對路徑、內部清單或對話逐字稿。只有實際推到共用分支的檔案能透過 Git 換機接手。每次 commit、push 仍遵循本檔的 owner 授權規則。

## Owner 的指示

- **每做完一個部分，在 `docs/devlog/` 留一篇開發日誌**，寫給之後接手的人看。格式見 [docs/devlog/README.md](docs/devlog/README.md)。
- **每次開發都要依下方「本機互動讀本」規範交付 artifact。** 每篇開發日誌都要有對應的獨立互動頁。一次做多個階段也要逐篇補齊。日誌與讀本都完成並驗證後，才算交付。讀本只留在 owner 的 Mac，禁止加入 Git 或 commit。
- 這個專案不走 Trello，照計畫直接實作。
- **2026-12-09：先用替身模型開始 M1，GPU 上的驗證之後補。** Qwen3.5-0.8B 與 Qwen3.8-27B 是同一個架構（`model_type: qwen3_5`），可以在 Mac 的 CPU 上產生真實權重的 golden。所以 M1 先對它的 golden 開發，不等 GPU 環境的 gap report。27B 的 golden、gap report 與 GPU 上的驗收仍然要補，補上之前 M1 不算完成。設定檔是 `configs/proxy.qwen3_5_0_8b.toml`。

- **2027-01-01：owner 核准 [M5 Muse 整案](docs/M5-MUSE.md) 的 PR 0 及 A–L。** 階段內由 subagent 分工平行開發。每個 PR 都要有未參與該 PR 實作的 subagent 獨立審查，修正後重審最終版本，測試與必要 CI 通過才合併。此範圍已授權 commit、push、開 PR、修復與 merge，無須逐次詢問。不得擴及部署、依賴變更、其他里程碑或放寬驗收。
- **第 10 條限期例外。** A、B 完成可重跑的微型 HF Golden 與本機差距清單後，允許開發 Muse C–J 引擎與服務及 K、L 工具。僅限本次固定版本的純文字模型，模型或基準失效時先重驗，M5 結束或 owner 撤回即失效。正式 M0、30B 數值與 vLLM 對照仍須實測。

## 本機互動讀本

### 寫給第一次接觸 Toboggan 的人

用繁體中文，假設讀者從沒學過 LLM 或機器學習，也沒讀過前文。首頁先用一句日常問題，圖解從按下送出、文字轉成編號、模型逐步產生回答，到畫面顯示文字的過程。說清楚模型、Toboggan 和現有引擎 vLLM 各做什麼、為什麼自己做、達到哪些條件才可替換，以及現在還差什麼。進度或目標改變時同步更新。

篇幅與圖數不限，以讀懂為準。先用生活情境或具體例子講原理，再對應到真實程式。術語首次出現時就用白話解釋，保留中英文名稱並補進可搜尋的名詞表。正文要讓讀者不用操作、不展開日誌也能講出本次進展。

### 每篇的閱讀順序

1. **為什麼輪到這個問題？** 用讀者會問的話當標題，另標階段編號與日期。從使用者會遇到的現象切入，交代上一步做到了什麼、留下哪個問題，以及這一步如何推進整體目標。
2. **這次做了什麼？** 用具體例子搭配流程圖、時間軸或改動前後對照，解釋原本怎麼做、哪裡出問題、這次改了哪一步、為什麼這樣選。若只做診斷或量測，說清楚新發現與尚未改動的行為。
3. **怎麼知道有效？** 說明測試問題、對照組、方法、結果與對使用者的意義。數字要能追溯到日誌，附單位、比較方向及相關條件（如模型、硬體、樣本數）。例如「每秒總產出增加」和「第一個字更快出現」要分開說明。標明教學示意、容量試算、實測與未驗證，保留失敗、取捨及限制。不可把替身模型當正式驗收，或把兩種 Toboggan 設定的比較說成已追平 vLLM。
4. **動手試試。** 解說後至少提供一個能改變結果的簡單操作，例如切換新舊做法、拖動輸入長度或逐步播放。提示讀者改什麼、觀察哪裡，讓圖和白話解釋跟著更新。單純翻頁、搜尋或展開日誌不算實驗。
5. **技術上怎麼做到？** 另列關鍵演算法、程式路徑、設計取捨與驗證細節。文末提供可展開的排版版日誌、原文與來源連結，保留數據表和重跑指令。
6. **下一步為什麼必要？** 點出還沒證明的事與下一個問題。串好上一篇、下一篇和章節目錄，讓讀者能循序讀完，也能沿主線跳讀。

### 交付前逐項確認

- [ ] 即使在 WSL 或其他 worktree 開發，也回到 **Mac 主工作目錄** 的 `work/explainer/stages/` 新增可直接離線開啟的獨立 HTML。保留既有網址與互動，無需網路、模型或後端服務。
- [ ] 同步更新 `work/explainer/index.html`、`work/explainer/stages/index.html` 和 `work/explainer/stages/coverage.json`。按開發順序編入章節，每列用一句綠字摘要這次完成或發現了什麼，只看目錄也能跟上進度。
- [ ] 先讀本機 `work/explainer/stages/README.md`。更新讀本來源、互動素材、日誌對照與測試，再用 `.venv/bin/python -B work/explainer/.archive/build.py` 重建。不要只改生成的 HTML。若本機工具缺失，仍須按上述規格製作並驗證。
- [ ] 執行 `bash work/explainer/.archive/qa/verify.sh` 或等效的離線瀏覽器檢查。核對每篇日誌與頁面一一對應、數字與來源一致，實際操作新舊頁面、搜尋、名詞表和導覽，檢查桌機與手機窄版的圖表、文字及連結。
- [ ] 用 `git check-ignore -v` 核對頁面、素材、產生工具和原始量測檔均已忽略，確認 `git ls-files work/explainer` 沒有輸出。交付時附本機首頁、新篇連結和驗證結果。若無法存取 Mac 或尚未驗證，交接時明列缺項，不得宣告該階段已交付。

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
10. **從 M0 開始。** gap report 與 golden 存在之前，不寫 engine 程式碼。例外見上方 owner 在 2026-12-09 的指示：Qwen3.8 架構的 M1 可以先對替身模型的 golden 開發。Muse 另依上方 2027-01-01 限期例外。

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
