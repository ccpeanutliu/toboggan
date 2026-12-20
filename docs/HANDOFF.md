# 目前交接 · M3.5-B 串流與計時

2026-12-20。以 `main` 的 `cd352773e2da0956359f77b7f36c46db7adca59a` 為基準，工作分支 `feat/m35b-benchmark`。合併後從最新 main 接續。先核對 `git status --short --branch`、`git rev-parse HEAD` 與 `git worktree list`，保留其他 checkout 的修改。

- [M3.5 計畫](audit/2026-12-20-m35a.md)的 A、B 已整合，分工產物無須另套 patch。這輪只改 benchmark、報告、測試與文件，沒有修改 engine。
- [手冊](m0-runbook.md)說明 schema 2。舊報告缺少完整串流證據，正式比較時應重跑。首個 choice、首段文字和真實 token 時間必須分開解讀。
- Mac CPU 全套 491 項通過、1 項略過，WSL2 指定測試 132 項通過。見[開發日誌](devlog/2026-12-20-m35b.md)。M0 真實 fixture、正式模型、gateway 與同條件 vLLM 效能仍未驗證。

在鎖定依賴的 Python 3.12 環境重跑。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
ruff check --no-cache .
ruff format --check --no-cache .
```

下一步 M3.5-C 先針對共用 RNG 與單 token 的排隊時間寫回歸測試。從 `engine/core/sampler.py`、`engine/server/async_engine.py` 與 `engine/server/metrics.py` 核對第一輪審查，區分客戶端與伺服器時間。歷史重現腳本斷言舊版缺陷，請按個別案例複核。
