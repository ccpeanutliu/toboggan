# M4-C　讓混批跟單跑一致，量出逐請求計算的代價

## 做了什麼

在 RTX 4070 SUPER、WSL、PyTorch 2.15.0+cu132、Qwen3.5-0.8B BF16 上，延續 [M4-B](2026-12-27-m4b-batch-drift.md) 的四題反例。新增兩個互相獨立、預設關閉的實驗。引擎可以在載入模型時選用，工具 `tools.layerdiff` 和 `tools.m2_invariance` 都會記錄選項。未修改服務預設、排程、取樣、驗收門檻或 CUDA 全域旗標。

- `--request-local` 讓模型內的線性投影和正規化按請求各算一次。讀入階段各自保留完整輸入長度，解碼每筆一列。GDN 的 gated norm 切分時要乘上 head 數，最終正規化和詞彙表投影各取一列。單筆輸入沿用既有運算。沒有替換全域函式，模型各自持有設定。這是用相同運算形狀控制加總順序的對照組，沒有實作新的矩陣乘法核心。
- `--hf-conv` 使用 transformers 5.27.0 的 Qwen3.5 分組卷積做法，歷史沿用引擎原本的 K−1 格。只在 sm89 BF16 開放。此選項會影響單筆結果，必須在相同設定下重建單筆基準。

依 owner 指示，已將每階段製作本機離線互動頁、更新導覽、禁止提交的規則寫入 AGENTS.md。實測資料與頁面只放在 Git 忽略區。

## 為什麼分成兩個選項

混批與單跑相同，仍可能一起偏離 Hugging Face。先用 M2 對照兩種執行方式，再用 M1 對照外部標準答案，才能區分問題。改變批次大小會讓 GPU 選擇不同算法。逐請求操作減少這種差異，卻增加 GPU 工作啟動和讀取權重的次數。不能由這個實驗推論任意模型、任意硬體都逐位元一致。

## 量測與發現

### M2　每題生成 64 個片段

沿用 20 題的輸入規則。超過 1,024 的 chat_long_doc 和 raw_long 依原規則排除。其餘各取 64 步，不因 EOS 提早停止。每批最多 8 筆。全部比較完整序列，核對完成原因、搶占、錯誤與快取歸還。

| 模式 | 單跑與混批相同 | 單跑合計秒 | 混批合計秒 |
| --- | ---: | ---: | ---: |
| 預設 | 14/18 | 56.6 | 25.5 |
| 按請求計算 | 18/18 | 56.4 | 48.3 |
| 按請求計算及分組卷積 | 18/18 | 61.6 | 53.8 |

三組都跑了 192 步，沒有搶占或錯誤，均正常跑滿長度、歸還快取。 原版首次分歧從 1 起算為 raw_code 第 10 步、chat_system 第 56 步、chat_zh 第 18 步、chat_code 第 55 步。這輪按請求計算增加 22.8 秒，約 89%。表中各跑一輪，第三輪同機另有 CPU 測試。原版有四條輸出不同，不用這張表推算一般服務的效能。

### M1　與 Hugging Face 比較

前兩題沿用 M4-A 的 raw_short_en、chat_hello。另為上述四題在同一台 GPU 建立 Hugging Face golden。原版及只按請求計算，這四題都只有 3/4 通過。chat_code 最早觀察到差異在 `module.model.layers.12.linear_attn`，首先超過 0.01 上限的是 `module.model.layers.19.mlp`。最大層相對誤差為 0.013581，8 項超標。greedy 第 55 個片段同分分歧，模型分差為 0。依原有驗收規則，逐層誤差足以判定失敗。

只替換短距離卷積做對照，chat_code 和 raw_code 讀入階段的最大層誤差分別從 0.013581、0.007610 降到 0。原本用展開視窗與 FP32 乘加模擬卷積，GPU 上的捨入與分組卷積有差異。保留 CPU 的原做法。

兩項一起開啟，6/6 題通過，逐層、逐位置、最後 logits 的相對誤差都是 0，前端一致。greedy 各比對 256、53、256、39、113、240 個片段，完全相同。chat_system 的逐位置 top-1 比對仍有 1 個位置屬於既有近同分分類。未跑完整 20 題。

### 短測試　同一份輸出再計時

取固定題組前 8 筆，共 781 個輸入片段，每筆產生 8 個片段。使用原版單跑答案逐筆核對，兩組的 64 個輸出片段都相同。保持預設卷積，每組暖身一次，依 ABBA、BAAB 交錯各測四次。計時只含引擎 generate 和完成同步，沒有載入模型、分詞、HTTP 或 profiler。原版四次為 1.529、1.548、1.548、1.512 秒，中位數 1.539 秒。按請求切分為 2.824、2.829、2.826、2.820 秒，中位數 2.825 秒，耗時增加 83.6%。這次只量切分的代價，沒有用這個百分比推算分組卷積的效能。

## 重跑

在專案根目錄使用鎖定環境，模型已放在設定檔所指的本機目錄。以下用新的工作目錄保存各輪結果。M4-A 的兩份 golden 若不存在，可用同一個指令重新建立。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODEL_DIR="$HOME/models/Qwen3.5-0.8B"
D=$(mktemp -d)
export D
sed "s|work_dir = \"work\"|work_dir = \"$D\"|;s/device_map = \"cpu\"/device_map = \"cuda:0\"/;s/gpu_label = \"mac-cpu\"/gpu_label = \"wsl-cuda\"/" configs/proxy.qwen3_5_0_8b.toml > "$D/cuda.toml"
args=(--config "$D/cuda.toml" --model qwen3_5_0_8b --dtype bf16 --device cuda)
code=0
python -m tools.m2_invariance "${args[@]}" --max-tokens 64 || code=$?
test "$code" = 1
python -m tools.m2_invariance "${args[@]}" --max-tokens 64 --request-local
python -m tools.m2_invariance "${args[@]}" --max-tokens 64 --request-local --hf-conv
P=raw_short_en,chat_hello,raw_code,chat_system,chat_zh,chat_code
python -m tools.golden --config "$D/cuda.toml" --model qwen3_5_0_8b --dtype bf16 --prompts "$P" --out "$D/golden"
for flag in "" "--request-local"; do
  code=0
  python -m tools.layerdiff "${args[@]}" --golden "$D/golden" --prompts raw_code,chat_system,chat_zh,chat_code $flag --out "$D/control$flag.json" || code=$?
  test "$code" = 1
done
python -m tools.layerdiff "${args[@]}" --golden "$D/golden" --prompts "$P" --request-local --hf-conv --out "$D/combined.json"
```

<details><summary>交錯計時的完整重跑指令</summary>

```bash
python -B - > "$D/paired.json" <<'PY'
import json, os, statistics, time, torch
from tools.batch_drift import (Tokenizer,load_config,model_config,PROMPTS,encode_prompt,
    load_qwen3_8,LLMEngine,EngineConfig,SchedulerConfig,SamplingParams,greedy)
path=os.environ["MODEL_DIR"]
tok=Tokenizer(path)
cfg=load_config("configs/proxy.qwen3_5_0_8b.toml")
t=model_config(cfg,"qwen3_5_0_8b")["golden"]["thinking"]
ps=[encode_prompt(tok,p,t) for p in PROMPTS[:8]]
assert len(ps)==8 and max(map(len,ps))<=1024
models=[load_qwen3_8(path,torch.bfloat16,"cuda",request_local=v)[0] for v in (False,True)]
truth=[greedy(models[0],p,8,stop_at_eos=False) for p in ps]
conf=EngineConfig(num_kv_blocks=8*((max(map(len,ps))+24)//16),
    scheduler=SchedulerConfig(max_num_seqs=8,max_num_batched_tokens=4096,
    max_model_len=max(map(len,ps))+9))
engines=[LLMEngine(m,conf) for m in models]
params=SamplingParams(temperature=0,max_tokens=8,ignore_eos=True)
def trial(i):
    e=engines[i]
    start=e.num_steps
    torch.cuda.synchronize()
    clock=time.perf_counter()
    seqs=e.generate(ps,params)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-clock
    assert e.num_steps-start==8
    assert all(s.error is None and s.finish_reason=="length" and not s.num_preemptions for s in seqs)
    assert [s.output_ids for s in seqs]==truth
    e.cache.check_idle()
    return elapsed
for i in (0,1): trial(i)
runs=[[],[]]
for i in (0,1,1,0,1,0,0,1):
    runs[i].append(trial(i))
print(json.dumps(dict(samples=runs,seconds=[statistics.median(a) for a in runs],
    prompts=[p.id for p in PROMPTS[:8]],tokens=sum(map(len,ps)))))
PY
cat "$D/paired.json"
```

</details>

```bash
ruff check --no-cache .
ruff format --no-cache --check .
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
# WSL 另跑
python -B -m pytest -q -p no:cacheprovider --tb=short -rs -m 'gpu or not gpu' tests/unit/test_request_ops.py tests/unit/test_batch_drift.py tests/gpu/test_request_local.py tests/gpu/test_triton_norm.py
```

Mac 完整套件 658 passed、1 skipped、16 deselected。WSL 初輪 655 passed、1 skipped、14 deselected，之後加入卷積和報告測試，最後一次以 `-k "not ten_thousand_requests_leave_both_pools_idle"` 複跑，657 passed、1 skipped、17 deselected。萬筆快取歸還測試在 WSL 初輪及 Mac 完整套件通過。兩端略過的是缺少 M0 fixture 的測試。兩端 Ruff 檢查和格式通過。WSL 指定套件含 GPU 共 30 passed，涵蓋 31/32 長度邊界、交換順序、混合四筆、卷積歷史、兩種精度與批次縮小。另一次 Mac 測試在改檔途中載入舊版 loader，因新參數報錯，固定檔案後已用新程序完整重跑。

## 下一步

保留這兩個選項作為實驗對照。優先找出能維持相同運算順序又能共用整批計算的投影和正規化方案。驗證時同時看單跑對 HF、混批對單跑與相同輸出的未插樁計時。正式 27B、A100/H100、gateway、vLLM 及完整負載都未驗證。
