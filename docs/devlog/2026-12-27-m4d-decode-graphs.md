# M4-D　保留逐請求精度，重播 GPU 解碼工作

## 做了什麼

沿用 [M4-C](2026-12-27-m4c-request-local.md) 的逐請求計算與分組卷積，在 RTX 4070 SUPER、Qwen3.5-0.8B BF16、PyTorch 2.15.0+cu132 上加入選用的 CUDA Graph。這一輪實作與驗收都在離線引擎。預設路徑與服務設定不變。

- [載入器](../../engine/loader/safetensors.py) 可指定 `request_local=True, hf_conv=True, decode_graphs=(2, 8)`。本輪在 sm89 BF16 限制為 1～2 種批次大小，各為 2～8 筆，避免任意批次都占一份顯存。工具 `tools.m2_invariance` 將選項、實際重播步數和結果寫入獨立報告。
- [重播實作](../../engine/models/decode_graphs.py) 將連續的 GDN 解碼層分組，在各組第一次執行時用獨立暫存暖身、記錄 GPU 指令。分組依模型結構決定。重播包含 GDN 的卷積、遞迴更新、投影、正規化和該層的 MLP。每筆的計算順序仍照 M4-C。
- 讀入提示、單筆與未指定的批次大小沿用原流程。注意力層每一步需要的歷史長度不同，維持動態執行。建圖有一次性成本，第一次執行和後續重播分開觀察。

## 為什麼這樣做

M4-C 把投影與正規化按請求分開，讓 GPU 看到與單跑一樣的列數，代價是主機每一步要發出大量小工作。這次保留計算內容，把固定的指令序列交給 GPU 重播。每個解碼步驟仍用當下的輸入重新計算。

CUDA Graph 會記住記憶體位置。批次大小相同不代表請求相同，所以上一步的狀態格不能直接綁入圖。每次先從當前 CacheView 複製卷積及遞迴狀態，成功後才寫回當前請求的格子。執行例外由既有引擎中止該批。此實驗限定單引擎、單串流、固定權重與運算、推論模式。更換參數地址、切換串流或啟用 autocast 都會拒絕重播。

## 量測與發現

### M2 完整比較

沿用 20 題與 1,024 個輸入片段的上限。依原規則排除 chat_long_doc、raw_long。每題 greedy 產生 64 個片段，最多同時 8 筆。未修改容許誤差或放寬驗收。

- 單跑 69.4 秒，混批 17.6 秒，含首次建圖。18/18 完整序列相同、192 步、0 搶占、沒有錯誤，每筆跑滿長度並歸還快取。三次讀入之後各有 63 步解碼，189 步均使用重播。
- 另外在同一個程序先跑 M4-C，再跑 M4-D，兩者皆用逐請求投影和 HF 分組卷積，唯一的設定差異是重播。每種各跑一次，混批時間為 62.431 和 17.797 秒，耗時少 71.5%。18 題的 1,152 個輸出片段逐一完全相同。計時排除載入權重，包含分批、首次建圖及同步。這組各一輪且順序固定，與上面單獨驗收的 17.6 秒是不同輪次。

### 同一份短輸出交錯計時

固定前 8 題，總共 781 個輸入片段。每題生成 8 步。三組都使用相同的 HF 分組卷積，每次都對照單跑的全部 64 個輸出片段，核對結束原因、步數、搶占和快取歸還。A 整批計算，B 逐請求計算，C 在 B 的基礎上開啟重播。A 僅作本次短測的速度對照。

| 做法 | 首輪秒 | 暖身後中位秒 | 另測讀入與第一步秒 | 另測後七步秒 |
| --- | ---: | ---: | ---: | ---: |
| A 整批，HF 卷積 | 1.847 | 1.845 | 0.466 | 1.363 |
| B 逐請求，HF 卷積 | 3.301 | 3.500 | 0.678 | 2.719 |
| C 逐請求，HF 卷積，解碼重播 | 2.068 | 1.380 | 0.700 | 0.695 |

各組先跑一次，之後以 ABCCBA、BCAACB 順序交錯各量四次取中位數。計時包含引擎 generate 和完成同步，排除載入模型、分詞和 HTTP。另做一次中途同步的拆分計時，這兩欄不應相加代替四輪中位數。首次各跑一次，受共用初始化、暖身和建圖影響。

暖身後，C 比 B 耗時少 60.6%，比 A 少 25.2%。另測後七步，C 比 B 耗時少 74.4%。讀入階段未加速。第一次 C 比 A 慢。用 torch.cuda.memory_allocated 在建立 8 筆圖的那輪前後量到淨增加 156,499,968 bytes（149.25 MiB），只涵蓋 PyTorch 已配置的張量，不代表顯卡全部占用或峰值。這輪共執行 42 次解碼重播步驟。

### 正確性與回歸

單筆流程不啟用重播。用 M4-C 的逐請求和 HF 分組卷積設定重跑 M1，六題都通過。逐層、逐位置、最後 logits 相對誤差皆為 0，greedy 輸出全數一致。chat_system 的逐位置 top-1 仍有一個位置屬於原有近同分分類。

[GPU 測試](../../tests/gpu/test_decode_graphs_cuda.py) 用 tiny 權重在兩種卷積下逐步核對輸出、各層 KV、卷積及遞迴狀態。涵蓋 4 → 3 → 2 筆、插入新請求、已釋放格子重用、改用另一個分頁池和換權重。未登記的 3 筆不重播。[CPU 測試](../../tests/unit/test_decode_graphs.py) 另驗證錯誤輸入、寫回對象及重播失敗保護。

Mac 完整套件 665 passed、1 skipped（缺 M0 fixture）、18 deselected。WSL 指定 CPU 與 GPU 套件 19 passed。兩端 Ruff 檢查和格式通過。

## 怎麼重跑

在鎖定環境、專案根目錄執行。已有本機 0.8B 權重。以下指令保留原有 M4-C 報告。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODEL_DIR="$HOME/models/Qwen3.5-0.8B"
export D=work/2026-12-27-m4d
mkdir -p "$D"
sed 's|work_dir = "work"|work_dir = "work/2026-12-27-m4d"|;s/device_map = "cpu"/device_map = "cuda:0"/;s/gpu_label = "mac-cpu"/gpu_label = "wsl-cuda"/' configs/proxy.qwen3_5_0_8b.toml > "$D/cuda.toml"
python -B -u -m tools.m2_invariance --config "$D/cuda.toml" --model qwen3_5_0_8b --device cuda --dtype bf16 --max-tokens 64 --request-local --decode-graphs 2 8 --hf-conv
# 單筆比對沿用 M4-C 和 M4-A 的 GPU golden。若缺檔，先按 M4-C 日誌建立。
for mode in four diff; do
 if [ "$mode" = four ]; then P=raw_code,chat_system,chat_zh,chat_code; gold=work/2026-12-27-m4c/golden; else P=raw_short_en,chat_hello; gold=work/2026-12-27-m4-rmsnorm/golden; fi
 python -m tools.layerdiff --config "$D/cuda.toml" --model qwen3_5_0_8b --dtype bf16 --device cuda --request-local --hf-conv --prompts "$P" --golden "$gold" --out "$D/hf-$mode.json" > "$D/hf-$mode.log"
 tail -n +2 "$D/hf-$mode.log"
done
ruff check --no-cache .
ruff format --no-cache --check .
# Mac
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
# WSL
python -B -m pytest -p no:cacheprovider -q --tb=short -rs -m "gpu or not gpu" tests/unit/test_decode_graphs.py tests/gpu/test_decode_graphs_cuda.py tests/unit/test_request_ops.py tests/gpu/test_request_local.py
```

<details><summary>完整題組逐片段比較，含一次建圖</summary>

```bash
HF_CONV=1 python -B - > "$D/long.json" <<'PY'
import json, os, statistics, time, torch
from tools.batch_drift import (Tokenizer,load_config,model_config,PROMPTS,encode_prompt,
    load_qwen3_8,LLMEngine,EngineConfig,SchedulerConfig,SamplingParams,greedy)
path=os.environ["MODEL_DIR"]
tok=Tokenizer(path)
cfg=load_config("configs/proxy.qwen3_5_0_8b.toml")
t=model_config(cfg,"qwen3_5_0_8b")["golden"]["thinking"]
ps=[ids for p in PROMPTS if len(ids:=encode_prompt(tok,p,t))<=1024]
assert len(ps)==18
conf=EngineConfig(num_kv_blocks=8*((max(map(len,ps))+80)//16),
    scheduler=SchedulerConfig(max_num_seqs=8,max_num_batched_tokens=4096,
    max_model_len=max(map(len,ps))+65))
params=SamplingParams(temperature=0,max_tokens=64,ignore_eos=True)
def run(sizes):
    model,_=load_qwen3_8(path,torch.bfloat16,"cuda",request_local=True,hf_conv=True,decode_graphs=sizes)
    eng=LLMEngine(model,conf)
    torch.cuda.synchronize()
    start=time.perf_counter()
    seqs=eng.generate(ps,params)
    torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    assert len(seqs)==18 and eng.num_steps==192
    assert all(s.error is None and s.finish_reason=="length" and len(s.output_ids)==64
               and not s.num_preemptions for s in seqs)
    eng.cache.check_idle()
    if sizes:
        assert model.decode_graphs.replays==189
    return seconds,[s.output_ids for s in seqs]
a,base=run(())
b,new=run((2,8))
assert base==new
print(json.dumps(dict(local=a,replay=b,matched=len(base),tokens=sum(map(len,base)))))
PY
cat "$D/long.json"
```

</details>

<details><summary>三組短測與分段計時</summary>

```bash
HF_CONV=1 python -B - > "$D/paired.json" <<'PY'
import json, os, statistics, time, torch
from tools.batch_drift import (Tokenizer,load_config,model_config,PROMPTS,encode_prompt,
    load_qwen3_8,LLMEngine,EngineConfig,SchedulerConfig,SamplingParams,greedy)
path=os.environ["MODEL_DIR"]
tok=Tokenizer(path)
cfg=load_config("configs/proxy.qwen3_5_0_8b.toml")
t=model_config(cfg,"qwen3_5_0_8b")["golden"]["thinking"]
ps=[encode_prompt(tok,p,t) for p in PROMPTS[:8]]
assert len(ps)==8 and max(map(len,ps))<=1024
hf=bool(int(os.environ.get("HF_CONV","0")))
models=[load_qwen3_8(path,torch.bfloat16,"cuda",request_local=i!=0,hf_conv=hf,
                     decode_graphs=(8,) if i==2 else ())[0] for i in range(3)]
truth=[greedy(models[0],p,8,stop_at_eos=False) for p in ps]
conf=EngineConfig(num_kv_blocks=8*((max(map(len,ps))+24)//16),
    scheduler=SchedulerConfig(max_num_seqs=8,max_num_batched_tokens=4096,
    max_model_len=max(map(len,ps))+9))
engines=[LLMEngine(m,conf) for m in models]
params=SamplingParams(temperature=0,max_tokens=8,ignore_eos=True)
def trial(i,split=False):
    e=engines[i]
    start=e.num_steps
    torch.cuda.synchronize()
    clock=time.perf_counter()
    if split:
        seqs=[e.add_request(p,params) for p in ps]
        e.step()
        torch.cuda.synchronize()
        mid=time.perf_counter()
        while e.has_unfinished():
            e.step()
            assert e.last_step_ran
    else:
        seqs=e.generate(ps,params)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-clock
    assert e.num_steps-start==8
    assert all(s.error is None and s.finish_reason=="length" and not s.num_preemptions for s in seqs)
    assert [s.output_ids for s in seqs]==truth
    e.cache.check_idle()
    return [mid-clock,elapsed-(mid-clock)] if split else elapsed
cold=[trial(i) for i in range(2)]
before=torch.cuda.memory_allocated()
cold.append(trial(2))
persistent=torch.cuda.memory_allocated()-before
runs=[[],[],[]]
for i in (0,1,2,2,1,0,1,2,0,0,2,1):
    runs[i].append(trial(i))
phases=[trial(i,True) for i in range(3)]
assert models[2].decode_graphs.replays==42
print(json.dumps(dict(hf_conv=hf,graph_bytes=persistent,phases=phases,cold=cold,samples=runs,seconds=[statistics.median(a) for a in runs],
    prompts=[p.id for p in PROMPTS[:8]],tokens=sum(map(len,ps)))))
PY
cat "$D/paired.json"
```

</details>

## 下一步

確認不同批次、長度與取消或搶占時的效益，再評估是否提供服務端選項與暖身策略。保留未建圖的逐請求路徑作為對照。完整 GPU M1、27B、A100/H100、HTTP 負載與 vLLM 比較仍未驗證。
