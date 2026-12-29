# M4-H　CUDA Graph 冷啟動與實測回本點

## 做了什麼

[M4-G](2026-12-29-m4g-graph-sweep.md) 量的是圖已建好後的服務。這次新增[冷啟動比較工具](../../tools/graph_startup.py)和[單元測試](../../tests/unit/test_graph_startup.py)，在[既有的 HTTP 觀測](../../tools/dynamic_graphs.py)保留客戶端收到第一段非空文字的時間。只改量測與測試，沒有改排程器、推論實作或服務預設。

以 [M4-C](2026-12-27-m4c-request-local.md) 逐請求運算與 HF 分組卷積為共同基準，比較 `off` 不重播與 [M4-F](2026-12-27-m4f-graph-budget.md) 共用暫存的 `shared`。兩者都在同一台 WSL2、RTX 4070 SUPER 上使用 Qwen3.5-0.8B BF16、PyTorch 2.15.0+cu132。每批大小剛好是 2 或 8 時才建立對應的解碼圖。每種大小包括六組 GDN 層，各組依序使用共用的暫存。

## 為什麼這樣做

分開量三個時間，避免把其他啟動工作算到 CUDA Graph 上。

1. **整個程序重啟。** 每個策略每輪另開 Python 程序。從父程序啟動子程序前的單調時鐘起算，包括載入模組、CUDA 初始化、模型、tokenizer、題目編碼、引擎與本機測試伺服器。沒有事先跑模型。18 筆同時送，每筆 4 個 token。每個子程序跑兩批，同一份圖保留到程序結束。三輪順序依序為關／開、開／關、關／開。未清除作業系統的檔案快取，不能當作主機剛開機的磁碟讀取成績。
2. **模型已就緒、圖還沒建。** 先關閉圖跑一批 18 筆，讓共用的執行環境就緒。每種情境每輪從空圖開始，第一批需要時現建，後續沿用。每批把兩個策略各跑一次，交替先後順序。各自從開始送件計到全部收完並同步 GPU。每批間測試程式重開本機 socket 與 HTTP 客戶端的時間、其他策略的執行時間均不計入累計。模型、引擎與策略的圖跨批保留。
3. **建圖本身。** 在實際的 `DecodeGraphs._build` 前後讀主機單調時鐘，包含暫存、暖身、錄製及該路徑本來就會發生的同步。沒有為計時額外插入同步。這是主機停留在建圖函式的時間，無法單獨代表 GPU 執行時間。它已包含在首批耗時裡，不能再加一次。

每次均使用本機 Unix socket、HTTP/SSE，從 [M4-G 的固定題序](../../tools/graph_sweep.py)取前 N 題，各批重複相同輸入。使用 greedy，忽略 EOS，讀完題目時已產生第一個 token，因此每筆輸出 2 個 token 時只有一步解碼。每批清空請求並驗證快取歸還，無跨批答案快取。

**回本定義。** 同輪配對，按批累加「不重播耗時減去共用雙圖耗時」。重啟組只在第一批額外計入啟動到送件的時間。每個批次邊界取三輪累計差值的中位數，第一次為正且之後到測試結束都為正的邊界算回本。只看實際完成的整批，沒有內插、推算或保證之後永遠領先。每批 8 筆時若第一批已領先，只能說 8 筆完成時已回本。單筆根本不建圖，無論秒數差距都不報回本點。

## 量測與發現

### 全新程序

三輪各策略的中位數，單位為秒。起點相同，均從啟動 Python 起算。

| 策略 | 模型與引擎就緒 | 開始送件 | 首段非空文字 | 18 筆全部完成 |
| --- | ---: | ---: | ---: | ---: |
| 不重播 | 3.238 | 4.295 | 5.564 | 8.484 |
| 共用雙圖 | 3.105 | 4.122 | 5.314 | 7.361 |

首段非空文字取這批中最早的一筆，與第一個可能為空的 SSE choice 分開。從送件起算為 1.248 與 1.219 秒。兩組在建圖前的載入時間已有差距，而且先讀題才進入解碼，不能把首段文字的差距歸功於建圖。三輪皆在第一批 18 筆完成時領先，配對後累計節省中位數 1.123 秒，第二批共 36 筆時為 2.973 秒。

三輪各自的建圖時間合計為 624、655、620 ms，中位數 **624 ms**。每次都先建 8 筆，再建 2 筆。各自的中位數為 480 和 149 ms，分開取中位數再相加與逐輪加總後取中位數會有差異。

### 逐批回本

建圖欄取三輪首批的建圖時間中位數。首批、後續兩欄僅列送件到完成的時間，前者取三輪首批中位數，後者取所有後續批次中位數。18 筆一列是上面的全新程序實驗，只有這一列的回本計算包括程序啟動。其餘各列模型已就緒。破折號代表無適用的圖或在觀測範圍內未回本。

| 同時送入 | 每筆輸出 | 建圖 ms | 首批不重播 / 共用 s | 後續不重播 / 共用 s | 實測至幾筆 | 回本點 | 三輪各自回本 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 2 | 147 | 0.241 / 0.331 | 0.240 / 0.206 | 12 | 12 | 12 / 4 / — |
| 8 | 2 | 417 | 0.869 / 1.074 | 0.904 / 0.650 | 40 | 16 | 24 / 16 / 16 |
| 2 | 4 | 140 | 0.470 / 0.385 | 0.452 / 0.234 | 16 | 2 | 4 / 2 / 2 |
| 8 | 4 | 414 | 1.516 / 1.261 | 1.507 / 0.826 | 32 | 8 | 8 / 8 / 8 |
| 2 | 12 | 147 | 1.259 / 0.631 | 1.187 / 0.476 | 8 | 2 | 2 / 2 / 2 |
| 8 | 12 | 410 | 4.196 / 1.932 | 4.127 / 1.501 | 24 | 8 | 8 / 8 / 8 |
| 1 | 4 | 0 | 0.237 / 0.221 | 0.245 / 0.260 | 3 | — | — / — / — |
| 18 | 4 | 624 | 4.189 / 3.204 | 3.638 / 1.930 | 36 | 18 | 18 / 18 / 18 |

- 模型就緒後，兩筆圖各情境中位數約 140～147 ms，八筆圖約 410～417 ms。每筆輸出 4 個片段時，兩筆一批的首批累計差中位數為省 69 ms，其中一輪到第二批才回本。八筆一批的首批省 245 ms，三輪均領先。
- 每筆輸出 12 個片段時，每批有 11 步解碼可重播，兩筆和八筆兩組都在首批回本。八筆一批的三輪首批配對差中位數已省 2.192 秒。
- 每筆只輸出 2 個片段時，八筆圖第一批多花 202 ms，第二批累計只省 20 ms，第三批累計省 356 ms。三輪各自在第 24、16、16 筆回本。兩筆圖的波動更大，見下方延長複測。
- 每次只來一筆的控制組沒有建圖也沒有重播。請求數只有在能湊成適用的解碼大小、圖留在同一引擎時才有意義。這些筆數不能套到任意到達間隔或未測過的長度。

### 2 筆同時送、每筆 2 個片段的延長複測

原始三輪在 12 筆時的累計差距分別是省 88 ms、省 96 ms、多花 150 ms。中位數到最後一個觀測點才轉正，無法藉此判斷之後會不會再次落後。因此另起程序，在相同題序與設定下重做三輪，每輪延長至 16 批、32 筆。這是看到初測結果後追加的獨立複測，原表保留不動，兩次的樣本不串接。

複測的建圖中位數為 146 ms。第一批不重播與共用分別花 0.245 與 0.334 秒，後續各批中位數為 0.244 與 0.188 秒。累計差的中位數到第 12 筆仍慢 11 ms，第 14 筆轉為省 90 ms，到 32 筆時省 197 ms。三輪各自的回本點為 14、6、30 筆。短回答每批能省的時間少，量測波動影響很大，不宜將 14 筆設為固定啟用門檻。

### 正確性

兩種策略各做一次 18 題 × 64 步長測，每種策略的 1,152 個輸出 token ID 都與單獨推論一致，皆為 18/18。共用雙圖長測重播 189 步。含延長複測的 HTTP 計時共 306 批、1,218 筆、5,400 個輸出 token，與長測的等長前綴全部一致，所有請求均收到非空文字。這些數字不含關閉圖的準備批次。每一批核對 SSE 結尾、用量、引擎輸出、批次大小、建圖與重播次數、無搶占和快取歸還。後續批次不准再建圖，PyTorch 張量已配置量必須回到批次開始時的值。

## 怎麼驗證的

在 repo 根目錄使用已安裝專案依賴的環境。WSL 需有 [0.8B 設定檔](../../configs/proxy.qwen3_5_0_8b.toml)指定的本機模型與 tokenizer。先執行長測生成當次獨立比對用的檔案，後續子程序直接讀取參考答案，避免冷啟動前意外暖機。每種比較最後一行才是完整摘要。

```bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p work
D=$(mktemp -d work/m4h.XXXXXXXX)
python -B -m tools.graph_startup > "$D/gate.json" 2> "$D/gate.log"
python -B -m tools.graph_startup --reference "$D/gate.json" --fresh > "$D/fresh.jsonl" 2> "$D/fresh.log"
python -B -m tools.graph_startup --reference "$D/gate.json" > "$D/waves.jsonl" 2> "$D/waves.log"
python -B -m tools.graph_startup --reference "$D/gate.json" --one-step > "$D/short.jsonl" 2> "$D/short.log"
python -B -m pytest -p no:cacheprovider -m 'gpu or not gpu' -q --tb=short \
  tests/unit/test_graph_startup.py tests/unit/test_graph_sweep.py \
  tests/unit/test_graph_budget.py tests/unit/test_decode_graphs.py \
  tests/gpu/test_decode_graphs_cuda.py tests/unit/test_dynamic_graphs.py
```

Mac 使用相同的離線與執行緒設定，完整套件會在 localhost 啟動測試伺服器。兩端也執行下列 Ruff 與 Git 檢查。

```bash
python -B -m pytest -p no:cacheprovider -q --tb=short tests/unit/test_graph_startup.py
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
ruff check --no-cache .
ruff format --no-cache --check .
git diff --check
```

另跑延長複測，沿用同一份長測參考資料。

```bash
python -B - "$D/gate.json" > "$D/extended.jsonl" <<'PYTHON'
import json, sys
from tools.graph_startup import emit, run_waves, summarize
with open(sys.argv[1]) as f:
    gate = json.load(f)
assert all(gate["checks"][m]["matched"] == 18 for m in ("off", "shared"))
cases = {(2, 2): 16}
pairs = []
for pair in run_waves("configs/proxy.qwen3_5_0_8b.toml", gate, cases):
    emit("pair", **pair)
    pairs.append(pair)
emit("summary", cases=summarize(pairs, cases))
PYTHON
```

Mac 新增單元測試 11 passed，預設完整套件 701 passed、1 skipped（缺 M0 fixture）、21 deselected。首次在受限環境執行時，測試伺服器無法綁定 localhost，改在可使用本機 socket 的環境完整重跑通過。WSL 指定套件 48 passed。兩端 Ruff 檢查、格式與 Git 差異檢查通過。

以下從四份逐批輸出重算摘要。任一輪遺漏或與摘要不符都會失敗。

```bash
python -B - "$D" <<'PYTHON'
import json, sys
from pathlib import Path
from tools.graph_startup import ONE_STEP, RESTART, WAVES, summarize
for name, cases in (("fresh", RESTART), ("waves", WAVES), ("short", ONE_STEP), ("extended", {(2, 2): 16})):
    with (Path(sys.argv[1]) / (name + ".jsonl")).open() as f:
        *pairs, last = map(json.loads, f)
    assert last == {"kind": "summary", "cases": summarize(pairs, cases)}
    print(name, len(pairs), "paired series verified")
PYTHON
```

四份摘要均通過重算，依序為 3、15、6、3 組配對序列。另由逐批紀錄獨立核對時間差、回本點、請求數、建圖及重播次數。

## 還沒做與下一步

建圖成本只在使用該大小的解碼圖時才發生。保持服務預設不變，還沒用正式長尾流量比較預先建圖與按需建立。每格三輪、少量固定題目、本機 HTTP、預先編碼且沒有搶占，無法直接推論正式服務的回本點。GPU 未隔離負載，啟動還會受檔案快取影響。

依[原計畫 M4](../PLAN.md#m4效能)和[後續效能決策](../decisions/0001-models-and-performance.md)盤點，建議接著做切分長輸入，避免單條長題占用整個排程步驟。還需處理加速核心與服務整合、固定工作負載的同條件比較。正式機的 27B、M0 基準、A100/H100 與加速後 M1/M2 驗收尚未完成。完整清單見[里程碑](../status.md#m4-效能)。
