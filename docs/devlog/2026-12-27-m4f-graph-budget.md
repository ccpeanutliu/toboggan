# M4-F　解碼重播的暫存空間與批次選擇

## 做了什麼

[M4-E](2026-12-27-m4e-dynamic-graphs.md) 的開圖實驗顯示，分散流量多用 2 筆圖，突發流量多用 8 筆圖。這次同時檢查兩個問題。第一是能否降低每一種圖本身需要的空間，第二是只保留一種批次大小會錯過哪些工作。

- [載入器](../../engine/loader/safetensors.py) 新增選用參數 `share_graph_state=True`。需搭配 `request_local=True` 和非空的 `decode_graphs`，延續原有硬體和精度檢查。預設仍關閉，原先的每組獨立配置可做對照。
- [解碼實作](../../engine/models/decode_graphs.py) 讓同一種批次大小的各組 GDN 層輪流使用同一批暫存張量。每筆請求真正的 KV、卷積和遞迴狀態仍然獨立。沒有減少精度、變更模型計算或改寫排程。
- [比較工具](../../tools/graph_budget.py) 可在 CPU 直接執行各層檢查資料搬移，也能在支援的 GPU 上進行 64 步正確性驗收、HTTP 串流計時、常駐與峰值配置比較。

## 為什麼這樣做

Qwen3.5-0.8B 有 6 組線性注意力層，每組 3 層，中間隔著一般注意力層。M4-D 每一組都保留自己的卷積和遞迴暫存。重播只能在固定串流按順序進行，前一組的結果會先寫回自己的狀態格，後一組才複製輸入。這讓不同組可以使用相同地址。圖的輸入和輸出仍各自保留。

同一組內要同時容納各層與各筆資料，因此使用組內層序、請求位置、張量形狀和型別區分暫存。每個批次大小建圖時各自建立一個容器。改成並行執行或多串流前需要重新檢查生命週期。

## 量測與發現

### CPU 正確性和暫存張量

在 Mac 以 Qwen3.5-0.8B BF16 執行 PyTorch 逐請求運算。CPU 對照直接執行每一組的運算，沿用相同的讀入、寫回和暫存配置程式碼。每個配置都和單跑 greedy 比對全部 18 題 × 64 步，確認正常結束並歸還所有快取。

| 批次大小與配置 | 不重複的暫存格 | 張量 bytes | MiB | 單跑對照 |
| --- | ---: | ---: | ---: | ---: |
| 2、8 各組獨立 | 180 | 195,379,200 | 186.33 | 18/18 |
| 2 共用 | 6 | 6,512,640 | 6.21 | 18/18 |
| 8 共用 | 24 | 26,050,560 | 24.84 | 18/18 |
| 2、8 分別共用 | 30 | 32,563,200 | 31.05 | 18/18 |

以兩種批次大小都已使用的情境來看，輪用後少了 155.27 MiB（83.3%）。每個暫存格包含 16 × 128 × 128 個 FP32 遞迴元素和 6,144 × 3 個 BF16 卷積元素，合計 1,085,440 bytes。兩種大小都留時，格數從 6 × 3 × (2 + 8) 降到 3 × (2 + 8)。工具依實際配置的張量逐一去重計量。

這只涵蓋 GDN 暫存張量。模型權重、請求狀態、KV、圖的輸入輸出、CUDA 配置器保留的記憶體及其他工作空間另計。CPU 沒有建立 CUDA Graph。不能把上述百分比當成整張 GPU 的顯存節省率。

### 既有批次分布的試算

根據 [M4-E 的逐批次統計](2026-12-27-m4e-dynamic-graphs.md#量測與發現)，固定其 HTTP 開圖組暖身後四輪的排程，計算各策略符合大小的解碼步數。

| 支援大小 | 突發，全部 123 步 | 分散，全部 571 步 |
| --- | ---: | ---: |
| 只留 2 筆 | 4 | 173 |
| 只留 8 筆 | 72 | 0 |
| 兩種都留 | 76 | 173 |

這是舊排程的覆蓋統計。改變執行速度會影響下一步同時在場的請求，每一步的成本也不同。保留兩種大小並共用暫存是混合流量的優先驗證對象。圖在首次碰到符合大小的請求時才建立。若只碰到 2 筆，登記兩種大小也不會先配置 8 筆的空間。

### 2026-12-29　WSL 的 CUDA 正確性與建圖成本

在 NVIDIA GeForce RTX 4070 SUPER、PyTorch 2.15.0+cu132、Qwen3.5-0.8B BF16 上先產生逐題 greedy 參考答案，再按不重播、原本雙圖、共用 2、共用 8、共用雙圖的順序驗收。所有策略均使用逐請求運算及 HF 分組卷積。每種各 18/18、1,152 個片段全數相符，每輪均已歸還快取。

| 配置 | 重播步數 | 完整驗收秒 | GDN 暫存 MiB | 常駐增量 MiB | 首輪峰值增量 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 不重播 | 0 | 61.962 | 0.00 | 0.00 | 104.25 |
| 共用 2 筆 | 63 | 62.654 | 6.21 | 6.26 | 104.25 |
| 共用 8 筆 | 126 | 32.445 | 24.84 | 25.03 | 105.50 |
| 共用 2、8 筆 | 189 | 28.103 | 31.05 | 31.29 | 105.50 |
| 原本 2、8 筆 | 189 | 28.017 | 186.33 | 186.56 | 229.72 |

完整驗收每題各生成 64 個片段。表內秒數含首次建圖，只有一輪，順序固定，不能單獨推算建圖耗時。常駐增量是該策略全部圖都已建立後，PyTorch 已配置張量的淨增加量。首次峰值增量含該輪臨時配置。

### 2026-12-29　HTTP 串流實測

沿用本機 Unix socket 和預先分詞的輸入，按固定時間送件。突發組在 0、180、540、1,250 ms 送入 6、4、5、3 筆。分散組每隔 260～470 ms 送入下一筆，最後一筆在 6.118 秒。兩組使用相同的 18 題與輸出長度，順序和時刻獨立於 M4-E 的實驗。

初測和分散組每種配置各四輪，正向、反向、輪移兩位、輪移後反向。突發複測使用相同題目與送件時刻，四輪順序反過來執行。60 輪合計 1,080 筆、9,360 個輸出片段逐一通過，沒有搶占、額外建圖或常駐張量增長。最晚提交比預定晚 41.13 ms。首回應是第一個串流 choice，可能還沒有可見文字。最慢欄位取每輪 18 筆中最長的等待時間，再取四輪中位數。吞吐也是逐輪計算後取中位數。

| 流量 | 配置 | 完成中位秒（範圍） | 片段／秒 | 最慢首回應秒 | 最慢完成秒 | 重播／解碼 | 峰值增量估計 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 突發初測 | 不重播 | 7.234（7.157～9.294） | 21.57 | 4.822 | 6.652 | 0/85 | 103.20 |
| 突發初測 | 共用 2 筆 | 7.202（7.069～9.300） | 21.66 | 4.762 | 6.615 | 5/83 | 108.51 |
| 突發初測 | 共用 8 筆 | 3.906（3.724～5.743） | 39.97 | 1.591 | 3.256 | 56/81 | 128.13 |
| 突發初測 | 共用 2、8 筆 | 4.144（3.627～5.168） | 38.08 | 1.882 | 3.466 | 63/85 | 134.56 |
| 突發初測 | 原本 2、8 筆 | 3.823（3.742～5.824） | 40.81 | 1.598 | 3.167 | 59/85 | 288.81 |
| 突發複測 | 不重播 | 6.934（6.923～7.253） | 22.50 | 4.424 | 6.292 | 0/82 | 102.25 |
| 突發複測 | 共用 2 筆 | 6.943（6.844～7.186） | 22.47 | 4.408 | 6.337 | 4/84 | 108.51 |
| 突發複測 | 共用 8 筆 | 3.762（3.633～3.833） | 41.48 | 1.501 | 3.091 | 56/85 | 127.28 |
| 突發複測 | 共用 2、8 筆 | 3.662（3.598～3.731） | 42.60 | 1.516 | 3.002 | 58/82 | 134.49 |
| 突發複測 | 原本 2、8 筆 | 3.769（3.669～3.833） | 41.41 | 1.498 | 3.205 | 55/78 | 288.81 |
| 分散 | 不重播 | 7.748（7.706～7.769） | 20.14 | 0.294 | 3.133 | 0/200 | 99.85 |
| 分散 | 共用 2 筆 | 6.627（6.597～6.627） | 23.54 | 0.151 | 0.657 | 123/429 | 106.11 |
| 分散 | 共用 8 筆 | 7.752（7.675～7.868） | 20.12 | 0.352 | 3.103 | 1/199 | 124.88 |
| 分散 | 共用 2、8 筆 | 6.620（6.586～6.673） | 23.56 | 0.151 | 0.661 | 121/431 | 131.14 |
| 分散 | 原本 2、8 筆 | 6.585（6.562～6.694） | 23.69 | 0.156 | 0.650 | 128/424 | 286.41 |

重播與解碼步數取四輪合計。每個配置自己排程，解碼步數可以不同。完成時間包含等待後續送件的空檔，不能當作飽和吞吐量。

### 如何選擇

- 混合流量優先考慮共用雙圖。相對於原本雙圖，建圖後常駐增量從 186.56 降至 31.29 MiB，減少 155.27 MiB（83.2%），長測的重播步數同為 189。相對於不重播，突發複測整輪耗時少 47.2%，分散組少 14.6%。這兩個百分比包含重播本身的效果，共用暫存的主要收益是減少常駐配置。
- 只服務這次的分散流量時，2 筆圖已足夠。單留 2 筆圖和共用雙圖的完成中位數為 6.627、6.620 秒，差距小於各自的四輪波動，常駐增量卻相差 25.03 MiB。只留 8 筆圖時，分散組四輪合計只重播一次。
- 以突發流量為主且建圖常駐額度只有 26 MiB 時，8 筆圖放得下，兩種圖合計會超出。單留 8 筆時突發複測中位數為 3.762 秒。額度在此僅指常駐增量，還要為執行時峰值預留空間。

突發初測期間，每 10 秒用 `nvidia-smi` 取樣的整卡記憶體用量從 10,882 MiB 降至約 6,003 MiB。原本雙圖與共用雙圖的初測中位數為 3.823、4.144 秒。兩組的單輪時間範圍都很寬，因此保留初測，另以同一份工作複測。複測期間的整卡取樣約 6,131～6,349 MiB，兩種雙圖配置的中位數分別為 3.769、3.662 秒。整卡數字包含其他工作，僅供判讀測試條件。每種配置只有四輪，不能據此宣稱細微的速度差異能穩定重現。

## 怎麼驗證

Mac 在 repo 根目錄使用現有虛擬環境，所有模型檔案均取自本機。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=work/2026-12-27-m4f
mkdir -p "$D"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -B -m tools.graph_budget --cpu-check > "$D/cpu.json"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
ruff check --no-cache .
ruff format --no-cache --check .
git diff --check
```

Mac 完整套件 681 passed, 1 skipped, 21 deselected。略過的是尚缺 M0 fixture 的驗收。Ruff 程式碼與格式檢查通過，差異檢查通過。CPU 用的 PyTorch 版本為 2.15.0。

[CPU 回歸測試](../../tests/unit/test_graph_budget.py) 逐步比較原始運算、獨立暫存、共用暫存三者的輸出及 KV、卷積、遞迴張量，涵蓋取消、插入新請求、狀態格重用和未登記大小。另檢查暫存隔離、記憶體計數、量測前置條件和配置取捨。

### GPU 驗收指令

2026-12-29 已在 WSL 完成。指定套件 28 passed，含共用和不共用、HF 卷積開關、快取逐步比對、狀態格重用及搶占回歸。Ruff 與差異檢查通過。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=work/2026-12-27-m4f
mkdir -p "$D"
python -B -m pytest -p no:cacheprovider -m 'gpu or not gpu' -q --tb=short \
  tests/unit/test_graph_budget.py tests/unit/test_decode_graphs.py \
  tests/gpu/test_decode_graphs_cuda.py tests/unit/test_dynamic_graphs.py
python -B -m tools.graph_budget > "$D/gpu.json"
```

GPU 比較先關閉圖，再跑舊版雙圖、共用版 2 筆、8 筆、兩種都留。每種都要 18/18、1,152 個片段一致，並實際建過指定大小的圖。之後用固定種子 4070 重新排列題目，使用獨立的抵達時間和長度配置，每輪 18 筆共 156 個片段。經本機 HTTP 串流送出突發與分散流量，每種交錯四輪。任何輸出分歧、額外建圖或暖身後常駐配置變化都會中止比較。

顯存記錄使用 PyTorch 已配置的張量。共用一份權重，各策略的圖獨立保留。每個策略常駐量取首次完整驗收前後的配置差，暖身後峰值估計取該差額加上該策略四輪最大暫時增量，以排除其他策略已常駐的張量。另列第一次完整驗收的峰值增量。報告的 `frontier` 依常駐增量由小到大排序，只保留能縮短總耗時中位數的策略。選用前另看峰值、首回應及最慢完成延遲，並檢查多輪波動。

### 重跑突發複測

主測完成後，在相同的虛擬環境與執行緒設定下，讀取通過長測的報告，重新載入相同權重。逐題建立本輪輸出長度的參考，先以各題兩步建完所有指定大小的圖並驗證前綴。複測表的峰值估計沿用主測常駐增量，加上複測的暫時配置增量。

```bash
export D=work/2026-12-27-m4f
python -B - > "$D/recheck.json" <<'PY'
import asyncio, json, os, sys
from pathlib import Path
import torch
from engine.core.sequence import SamplingParams
from engine.models.decode_graphs import DecodeGraphs
from tools.dynamic_graphs import trial
from tools.graph_budget import POLICIES, load_case, greedy, state_bytes, workload, summarize, frontier

d = Path(os.environ['D'])
old = json.loads((d / 'gpu.json').read_text())
assert all(c['matched'] == 18 and c['tokens'] == 1152 for c in old['checks'].values())
tok, ps, engine = load_case('configs/proxy.qwen3_5_0_8b.toml', 'cuda')
jobs = workload(ps, 'burst')
truth = {j.name: greedy(engine.model, ps[j.name], j.length, stop_at_eos=False) for j in jobs}
plans, runs = {}, {}
for k, (sizes, share) in POLICIES.items():
    assert old['policies'][k] == [list(sizes), share]
    plans[k] = DecodeGraphs(sizes, shared_state=share) if sizes else None
    engine.model.decode_graphs = plans[k]
    seqs = engine.generate(list(ps.values()), SamplingParams(temperature=0, max_tokens=2, ignore_eos=True))
    assert all(s.finish_reason == 'length' and s.output_ids == truth[key][:2]
               for key, s in zip(ps, seqs, strict=True))
    engine.cache.check_idle()
    assert state_bytes(plans[k]) == old['checks'][k]['state_bytes']
    runs[k] = []
keys = list(plans)
rot = keys[2:] + keys[:2]
for order in (rot[::-1], rot, keys[::-1], keys):
    for k in order:
        engine.model.decode_graphs = plans[k]
        row = asyncio.run(asyncio.wait_for(trial(engine, jobs, ps, truth, tok), 300))
        runs[k].append(row)
        print(k, round(row['seconds'], 3), row['replays'], file=sys.stderr, flush=True)
summary = summarize(runs, old['checks'])
print(json.dumps(dict(runs=runs, summary=summary, frontier=frontier(summary,old['checks']),
                      arrivals=[vars(j) for j in jobs], device=torch.cuda.get_device_name())))
PY
```

## 還沒做與下一步

服務預設維持不變。下一步用獨立樣本重測不同到達密度與輸出長度，量測首次請求的等待和頻繁搶占時的恢復成本。尚未驗證正式流量、27B、A100/H100、gateway 及同條件 vLLM。
