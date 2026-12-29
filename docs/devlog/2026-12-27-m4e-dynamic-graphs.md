# M4-E　請求陸續抵達時，解碼重播能省多少時間？

## 做了什麼

新增 [動態量測工具](../../tools/dynamic_graphs.py) 和 [回歸測試](../../tests/unit/test_dynamic_graphs.py)。在 WSL 的 RTX 4070 SUPER、PyTorch 2.15.0+cu132、Qwen3.5-0.8B BF16 上使用同一份權重。對照組 A 沿用 [M4-C](2026-12-27-m4c-request-local.md) 的逐請求運算與 HF 分組卷積。G 只多開 [M4-D](2026-12-27-m4d-decode-graphs.md) 的 CUDA Graph，指定同時有 2 或 8 筆的 GDN 解碼步驟。未改動服務預設值。

專案中沒有可重播的正式流量紀錄。兩種合成到達排程都以實際時間送出請求，不等上一筆回來。輸入採 M2 的 18 題，排除超過 1,024 個片段的題目。每輪最多同時執行 8 筆，依序循環產生 8、12、16、10 個片段，合計 204 個，固定 greedy 並忽略 EOS。

- 突發組在 0、150、750、1,600 ms 分別送入 7、4、3、4 筆。
- 分散組第 i 筆從零起算，抵達時間是 i × 450 ms 加上循環偏移 0、70、−80 ms。最後一筆在 7.57 秒送出。
- HTTP 組用既有的 [本機測試服務](../../tools/http_profile.py) 和 [串流用戶端](../../tools/bench/client.py)，經私有 Unix socket 呼叫 `/v1/completions`，核對 SSE 結束、usage 和伺服器端每筆實際生成的 token ID。含協定及輸出解碼，排除服務啟停、輸入分詞和外部網路。首次回應指第一個 choice，可能沒有可見文字。
- 引擎組直接對 AsyncEngine 送出上述請求，另於 100、1,320 ms 送入兩筆，分別收到第 2、3 個片段時取消。已在執行的步驟可能多送一個，核對所有實際送出的前綴及 abort 結束原因。首個片段和完成時間依引擎派送時計算。兩組工作不同，僅在各組內比較 A、G。

## 為什麼這樣做

固定批次幾乎每一步都能重播。實際排程會讓長短請求混在一起，快的先結束，等候中的請求再加入。重播本身也會改變後面每一步的人數。因此保留相同的預定抵達時刻，允許兩組產生不同的批次，逐步統計排程器真正選到的批次大小，再用模型的重播計數核對。建圖後第一次重播也計入。讀入和搶占後重新讀入均不算解碼。

各排程與入口各開一個程序。先單跑產生參考答案，再各跑一次 A、G，另以 AGGA、GAAG 交錯量四輪取中位數。每輪從開始送件量到所有工作完成並同步 GPU，包含等流量的空檔。有效吞吐量只計入 18 筆完成的輸出。延遲從實際提交起算，各輪 18 筆完成請求取最近秩 P95，這個樣本數下就是最慢一筆，再取四輪中位數。這些數字適合比較本次實驗，無法估計線上長尾分布。

## 量測與發現

每格依序為 A → G。時間以秒計。

| 入口與流量 | 首輪 | 暖身後 | 耗時減少 | 有效片段／秒 | 最慢首回應 | 最慢完成 | 重播／解碼 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HTTP 突發 | 9.147 → 5.171 | 9.188 → 4.746 | 48.3% | 22.204 → 42.996 | 5.732 → 1.520 | 7.812 → 3.607 | 76/123 |
| HTTP 分散 | 9.515 → 8.179 | 9.627 → 8.175 | 15.1% | 21.190 → 24.954 | 0.307 → 0.156 | 4.111 → 0.759 | 173/571 |
| 引擎突發含取消 | 11.207 → 6.571 | 11.326 → 5.746 | 49.3% | 18.011 → 35.504 | 7.270 → 2.151 | 10.496 → 5.378 | 92/120 |
| 引擎分散含取消 | 11.298 → 10.116 | 11.501 → 9.700 | 15.7% | 17.738 → 21.032 | 1.902 → 0.465 | 6.743 → 4.905 | 76/226 |

重播步數是開啟圖後四輪合計，分母為全部解碼步數。總時間與吞吐量各自取中位數，互相換算會有些微差距。

| 同批請求數 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HTTP 突發 | 20 | 4 | 4 | 4 | 6 | 9 | 4 | 72 |
| HTTP 分散 | 398 | 173 | 0 | 0 | 0 | 0 | 0 | 0 |
| 引擎突發含取消 | 4 | 20 | 0 | 3 | 5 | 9 | 7 | 72 |
| 引擎分散含取消 | 49 | 63 | 30 | 16 | 14 | 28 | 13 | 13 |

本機 HTTP 串流的突發組總時間減少 48.3%，分散組減少 15.1%。引擎另加兩筆取消時分別減少 49.3% 和 15.7%。突發時較常湊滿 8 筆。分散時有許多步驟只剩 1 筆或落在 3～7 筆，無法重播，而且最後一筆需要等到 7.57 秒才送入。這次量到的是限時送件直到全部排空的時間，不能當作飽和吞吐上限。M4-D 的固定批次、輸出長度與本次不同，不能把百分比差額全歸因於流量。

HTTP 分散組的總時間受送件時刻限制，個別請求的改善更明顯。每輪最慢一筆的完成延遲中位數從 4.111 秒降到 0.759 秒，減少 81.5%。開圖後四輪只出現單筆和兩筆，僅建立 2 筆圖，首輪淨增 37.31 MiB。關圖時最多累積到 6 筆。這也說明不能直接拿關圖的批次分布預測開圖的命中率。

引擎兩種流量首輪建完兩種圖，PyTorch 已配置張量淨增 186.56 MiB，該輪相對起點的峰值增加分別為 229.71 和 257.82 MiB。包括當輪暫存，不代表整張顯卡的用量。後續量測沒有再建圖。四組共 40 輪，最晚實際提交落後預定時刻 30.88 ms。

### 正確性與資源

- 每輪 18/18 完整輸出逐一符合單跑的 token ID 與長度，均正確結束。引擎組額外的 40 筆取消全部核對前綴。每輪都檢查沒有未完成工作，KV block 和 GDN state slot 全部歸還。上述量測均未搶占。
- 另在分散組把 18 題各拉到 64 步，保留兩筆取消，G 含建圖 19.073 秒，1,152 個完整輸出片段和兩筆各 3 個片段的取消前綴全部一致。20 步讀入，192 步解碼中 170 步重播。這輪單獨驗證正確性，沒有配對測速。

### 縮小快取後發現另一個分歧

用 8 筆各 7 個輸入片段、8 個輸出片段的合成題，輸入是編號 1～8 各重複七次。每頁 4 格，32 頁時 A、G 都有 8/8 一致。改成 16 頁時後四筆都被搶占一次，兩組在最後一筆的第 3 步同樣選了 333，單跑選 220。獨立單跑把前兩個輸出 198、262 接到原題後面，一次讀入這 9 個片段，也得到 333。這把原因縮小到重算時改變了讀入與逐步解碼的邊界。關閉圖無法消除這個差異。

[引擎](../../engine/core/engine.py) 的逐請求模式遇到這種重算時，先讀入原始題目，再按原順序逐一補算已產生的片段。副本只借用排好的頁和狀態格，不會重複抽樣、送出或提交舊答案。此修正只在逐請求模式且讀入批次帶有既有輸出時執行。這次引擎兩組和 HTTP 突發組在修正前計時，HTTP 分散組在修正後。所有計時輪次都無搶占，沒有使用這條恢復路徑。代價是恢復時需按已產生長度逐步執行，重度搶占下的效能仍未量測。

修正後用 16 頁先關閉圖，再開圖跑兩輪。每輪都發生四次搶占，八筆完整輸出全數相符。回歸測試同時核對每次重新讀入的長度、重播次數及重用圖時沒有重建。另以同步引擎重跑 16、32 頁與開關圖四種組合，均為 8/8。

## 怎麼驗證

在 repo 根目錄使用既有虛擬環境，模型與 tokenizer 由 `configs/proxy.qwen3_5_0_8b.toml` 指向離線權重。下列 WSL 指令在 sm89 上逐一執行，避免 GPU 量測互相干擾。標準輸出為 JSON，標準錯誤列出各輪耗時、解碼人數分布、重播次數和新建的圖。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=work/2026-12-27-m4e
mkdir -p "$D"
for p in burst paced
do
  python -B -m tools.dynamic_graphs --profile "$p" > "$D/$p.json"
done
python -B -m tools.dynamic_graphs --profile paced --full > "$D/long.json"
python -B -m pytest -p no:cacheprovider -m 'gpu or not gpu' -q --tb=short \
  tests/unit/test_dynamic_graphs.py tests/unit/test_decode_graphs.py \
  tests/gpu/test_decode_graphs_cuda.py tests/unit/test_request_ops.py \
  tests/gpu/test_request_local.py tests/server/test_async_engine.py tests/unit/test_http_profile.py
for p in burst paced
do
  python -B -m tools.dynamic_graphs --profile "$p" --http > "$D/http-$p.json"
done
```

補查搶占時使用的同步對照如下。修正前在 16 頁兩種模式均有 1 筆不符，32 頁各 0 筆。修正後四組均為 0 筆。最後一行獨立比較原題與併入前兩個輸出的題目，仍可觀察到 220 和 333 的差別。

```bash
python -B - <<'PY'
import torch
from tools.dynamic_graphs import (
    load_config, model_config, load_qwen3_8, LLMEngine, EngineConfig,
    SchedulerConfig, SamplingParams, greedy,
)
cfg = model_config(load_config('configs/proxy.qwen3_5_0_8b.toml'), 'qwen3_5_0_8b')
model, _ = load_qwen3_8(cfg['path'], torch.bfloat16, 'cuda', request_local=True,
                        hf_conv=True, decode_graphs=(2, 8))
ps = [[i] * 7 for i in range(1, 9)]
truth = [greedy(model, p, 8, stop_at_eos=False) for p in ps]
for graphs in (None, model.decode_graphs):
    model.decode_graphs = graphs
    for pages in (16, 32):
        scheduler = SchedulerConfig(max_num_seqs=8, max_model_len=32)
        engine = LLMEngine(model, EngineConfig(pages, block_size=4, scheduler=scheduler))
        seqs = engine.generate(ps, SamplingParams(temperature=0, max_tokens=8, ignore_eos=True))
        engine.cache.check_idle()
        print(bool(graphs), pages, engine.scheduler.num_preemptions,
              sum(s.output_ids != t for s, t in zip(seqs, truth, strict=True)))
print(truth[-1][2], greedy(model, ps[-1] + truth[-1][:2], 1, stop_at_eos=False)[0])
PY
```

Mac 使用同樣的離線和執行緒設定，執行完整預設套件。兩端都執行 Ruff 和差異檢查。

```bash
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
ruff check --no-cache .
ruff format --no-cache --check .
git diff --check
```

Mac 完整套件 675 passed、1 skipped、19 deselected，略過的是尚缺 M0 fixture 的驗收。WSL 指定套件 45 passed。兩端 Ruff 通過，204 個檔案格式正確，差異檢查通過。原始報告與 Mac 離線互動頁均留在 Git 忽略區。

## 還沒做與下一步

目前保留 2、8 兩種圖供實驗使用。下一輪可以在獨立流量樣本比較只留 2 筆、只留 8 筆、同時留兩種圖的差異，同時考慮首輪等待、吞吐和顯存。正式流量的到達間距、輸出長度、取消率、外部網路、gateway、27B、A100/H100 和同條件 vLLM 對照仍未驗證。
