# M4-B　GPU 單筆與混批何時開始不同

## 結論

[M4-A](2026-12-27-m4a-rmsnorm.md) 的 4 題分歧可以用預設 PyTorch reference 重現。GPU 會依張量列數選擇矩陣乘法核心。對同一份輸入和權重，整批算與切出其中一筆算，有限精度下的結果可能不同。另有依列數改變加總順序的正規化。每步選最高分時，同分就選編號較小者。分數很接近時，小差異足以改變輸出，此後兩次生成的前綴也不同。

本輪新增[離線診斷](../../tools/batch_drift.py)及[測試](../../tests/unit/test_batch_drift.py)。沒有修改正式模型、排程、快取、取樣規則或 CUDA 全域預設。以 RTX 4070 SUPER、PyTorch 2.15.0+cu132、Qwen3.5-0.8B BF16 量測。結果不涵蓋 27B 或其他 GPU。

## 從兩筆請求重現

固定 A 的輸入為 `[101]`，B 重複同一個 ID，兩筆各生成兩步。只有 A 時輸出 `[198,410]`。逐一測試 B 長度 1～32，前 31 種的 A 不變，長度 32 時變成 `[198,2]`，重跑相同。這只是該組輸入的第一個分歧點。把 B 的 32 個片段改為重複 456 也得到相同分歧。

| 情境 | A 第二步的 410 分數 | 2 分數 | 選出 |
| --- | ---: | ---: | ---: |
| 只跑 A | 12 | 11.9375 | 410 |
| B 長度 31 | 11.9375 | 11.875 | 410 |
| B 長度 32 | 12 | 12 | 2 |

33 列的第一層 `linear_attn.in_proj_qkv` 中，A 的 6,144 個值有 5 個不同，最大絕對差 0.015625。獨立取相同的一列資料重複 33 次，單列呼叫走 GEMV，33 列走 GEMM，仍得到這 5 個差異，此時沒有排程或快取參與。第 11 層（索引 10）輸入 RMSNorm 另有 1/1,024 個值不同。縮小案例可以定位機制，實際題組要另外驗證。

## 固定題組與控制實驗

沿用 M2 的 20 題，排除超過 1,024 token 的兩題。每題生成 64 步，最多同時 8 筆。以原版單筆連續快取的 greedy 為基準，混批沿用分頁快取。核對每條長度、結束原因、無搶占、取樣和快取歸還。只比較到首次分歧為止，下表步數從 1 起算。

| 題目 | 首次分歧 | 單筆選出 / 前兩名分數 | 混批選出 / 前兩名分數 | 第一層 gate_proj 差異數 |
| --- | ---: | --- | --- | ---: |
| raw_code | 10 | 4673　23 / 22.875 | 460　22.875 / 22.875 | 19,743 / 71,680 |
| chat_system | 56 | 248068　22.625 / 22.5 | 198　22.625 / 22.625 | 33,394 / 121,856 |
| chat_zh | 18 | 101163　13.4375 / 13.375 | 220　13.375 / 13.375 | 22,855 / 82,432 |
| chat_code | 55 | 13131　19.875 / 19.875 | 17167　19.875 / 19.75 | 24,696 / 89,600 |

在讀入輸入的階段，工具用同一運算當下的輸入切片重算，分別記下第一個有差異的線性投影和正規化。四題最早量到的差異都是 `layers.0.mlp.gate_proj`，最大絕對差均為 0.015625。這項比較隔離了上游輸入差異，並未觀測所有算子。數值有差異不一定會改變最後選擇。

| 只在模型 forward 內改變運算列數 | 完全相同 | 首次分歧 |
| --- | ---: | --- |
| 原始混批 | 14/18 | 見上表 |
| 讀入時拆正規化（含 gated） | 14/18 | 同上 |
| 讀入時拆矩陣乘法 | 16/18 | chat_system 第 42 步、chat_zh 第 31 步 |
| 讀入時兩者都拆 | 16/18 | 同上 |
| 讀入與後續解碼都拆兩者 | 18/18 | 無 |

切分僅發生在選定運算內，最後把結果按原順序接回去。詞彙表評分、混批排程和分頁快取不動。這組對照指出批次相關數值差異足以解釋這次結果。它不能證明每個位置逐位元相等，也沒有量測逐筆計算的吞吐成本。工具用暫時包覆的函式，只能在獨立程序執行。

## 精度設定對照

raw_code 的第一層 gate_proj 以 20 列單算與 781 列混算時，CUDA trace 分別走 CUTLASS 32×32 與 Ampere 128×128 的核心。關閉 `allow_bf16_reduced_precision_reduction`，同一切片的差異從 19,743 個降至 0。其他三題該投影的差異也消失，但在後續的 down_proj 或 k_proj 仍有差異。關掉這項設定也改變了兩筆單跑的輸出（chat_system、chat_json）。在新設定下重建單筆基準，單跑與混批只有 13/18 一致，因此沒有採用這個全域變更。

## 重跑

在 repo 根目錄、鎖定環境執行。預設輸出 JSON。`--check` 在原始混批有分歧時回傳 1，方便追蹤後續修正。這次 mini 回傳 1，兩次 JSON 一致。正式 M2 驗收仍以原工具為準。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODEL_DIR="$HOME/models/Qwen3.5-0.8B"
D=$(mktemp -d)
python -B -m tools.batch_drift --model-dir "$MODEL_DIR" --suite mini > "$D/mini.json"
code=0
python -B -m tools.batch_drift --model-dir "$MODEL_DIR" --suite mini --check > "$D/check.json" || code=$?
echo "$code"
cmp "$D/mini.json" "$D/check.json"
python -B -m tools.batch_drift --model-dir "$MODEL_DIR" --suite m2 > "$D/m2.json"
python -B - "$D/m2.json" <<'PY'
import json, sys
r=json.load(open(sys.argv[1]))
for mode,miss in r["differences"].items():
    print(mode,len(r["lengths"])-len(miss),{k:v["step"] for k,v in miss.items()})
for key in r["differences"]["batch"]:
    print(key,r["prefill"][key])
PY
```

<details><summary>最小案例的長度測試與獨立 CUDA 重播</summary>

```bash
python -B - <<'PY'
import torch,os
from engine.loader.safetensors import load_qwen3_8
from engine.core.engine import EngineConfig,LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
m,_=load_qwen3_8(os.environ["MODEL_DIR"],torch.bfloat16,"cuda",prefer=("reference",))
e=LLMEngine(m,EngineConfig(num_kv_blocks=64,scheduler=SchedulerConfig(max_num_seqs=8,max_model_len=160)))
def run(p):
 s=e.generate(p,SamplingParams(temperature=0,max_tokens=2,ignore_eos=True))
 assert all(x.error is None and x.finish_reason=='length' for x in s)
 e.cache.check_idle()
 return s[0].output_ids
p=[list(range(101,101+n)) for n in (1,7,16,65,128)]
from unittest.mock import patch
import json
logits=m.logits
data=[]
for n in range(33):
 saved=[]
 def capture(h):
  y=logits(h)
  saved.append(y[0].float().cpu())
  return y
 with patch.object(m,"logits",capture):
  tokens=run([[101]]+([[101]*n] if n else []))
 row=saved[1]
 assert set(row.topk(2).indices.tolist())=={2,410}
 data.append([n,float(row[410]),float(row[2]),tokens[1]])
print(json.dumps(data))
print(run([[101],[456]*32]))

PY
python -B - <<'PY'
import os,torch, json
from torch.profiler import profile,ProfilerActivity
import torch.nn.functional as F
from engine.loader.safetensors import load_qwen3_8
m,_=load_qwen3_8(os.environ["MODEL_DIR"],torch.bfloat16,"cuda",prefer=("reference",))
layer=m.layers[0]
w=layer.linear_attn.in_proj_qkv.weight
x=layer.input_layernorm(m.embed_tokens(torch.full((33,),101,device="cuda",dtype=torch.long)))
assert torch.equal(x,x[0].expand_as(x))
out={}
for n in (1,32,33):
 F.linear(x[:n],w)
 torch.cuda.synchronize()
 with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
  out[n]=F.linear(x[:n],w)[0]
  torch.cuda.synchronize()
 print(n,[e.name[:180] for e in prof.events() if e.device_type==torch.autograd.DeviceType.CUDA])
idx=torch.where(out[1]!=out[33])[0]
print('1 vs 32', int((out[1]!=out[32]).sum()),'1 vs 33',len(idx))
for j in idx:
 dot=(x[0].double()*w[j].double()).sum()
 print(int(j),float(dot),float(dot.bfloat16()),*(float(out[n][j]) for n in (1,32,33)))
PY
```

</details>

<details><summary>重播第一層矩陣乘法並比較精度設定</summary>

```bash
export D
python -B - <<'PY'
import os, torch,json
from pathlib import Path
from engine.loader.safetensors import load_qwen3_8
from engine.core.engine import EngineConfig,LLMEngine
from engine.core.scheduler import SchedulerConfig
from engine.core.sequence import SamplingParams
from engine.core.greedy import greedy
from engine.frontend.tokenizer import Tokenizer
from tools.golden.prompts import PROMPTS
from tools.layerdiff.diff import encode_prompt
from tools.common.config import load_config,model_config
from unittest.mock import patch
import torch.nn.functional as F
m,_=load_qwen3_8(os.environ["MODEL_DIR"],torch.bfloat16,"cuda",prefer=("reference",))
tok=Tokenizer(os.environ['MODEL_DIR'])
thinking=model_config(load_config("configs/proxy.qwen3_5_0_8b.toml"),"qwen3_5_0_8b")["golden"]["thinking"]
ps={p.id:x for p in PROMPTS if len(x:=encode_prompt(tok,p,thinking))<=1024}
d=Path(os.environ['D'])
from torch.profiler import profile,ProfilerActivity
lin=F.linear
names={id(w):n for n,w in m.named_parameters()}
rows={}
store={}
def tap(x,w):
 name=names[id(w)]
 if name in ['layers.0.mlp.gate_proj.weight','layers.0.mlp.up_proj.weight']:
  store[name]=(x.clone(),w)
 return lin(x,w)
ids=list(ps.values())[:8]
eng=LLMEngine(m,EngineConfig(num_kv_blocks=400,scheduler=SchedulerConfig(max_num_seqs=8,max_model_len=730)))
with patch.object(F,'linear',tap):
 seqs=eng.generate(ids,SamplingParams(max_tokens=1,temperature=0,ignore_eos=True))
assert all(s.finish_reason=='length' for s in seqs)
for name,(x,w) in store.items():
 print(name,x.shape,w.shape,flush=True)
 rows[name]={}
 for flag in (True,False):
  torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flag
  a=x[6:26]
  with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as p:
   y=lin(a,w)
   z=lin(x,w)[6:26]
   torch.cuda.synchronize()
  ks=[e.name[:150] for e in p.events() if e.device_type==torch.autograd.DeviceType.CUDA]
  delta=(y-z).abs()
  r=dict(kernels=ks,changed=int(torch.count_nonzero(delta)),max_abs=float(delta.max()))
  print(flag,r,flush=True)
  rows[name][flag]=r
(d/'gate.json').write_text(json.dumps(rows))

PY
python -B - "$D" <<'PY'
from pathlib import Path
import sys,os,torch,json
from tools.batch_drift import _run,Tokenizer,load_config,load_qwen3_8,model_config,encode_prompt,PROMPTS
d=Path(sys.argv[1])
path=os.environ["MODEL_DIR"]
tok=Tokenizer(path)
cfg=load_config("configs/proxy.qwen3_5_0_8b.toml")
t=model_config(cfg,"qwen3_5_0_8b")["golden"]["thinking"]
ps={p.id:x for p in PROMPTS if len(x:=encode_prompt(tok,p,t))<=1024}
model,_=load_qwen3_8(path,torch.bfloat16,"cuda",prefer=("reference",))
assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
from engine.core.greedy import greedy
def solo():
    return {k:greedy(model,p,64,stop_at_eos=False) for k,p in ps.items()}
original=solo()
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
ref=solo()
print("changed solo",[k for k in ps if ref[k]!=original[k]])
batch,_=_run(model,ps,64,"batch")
print("strict matched",sum(ref[k]==[s[0][0] for s in batch[k]] for k in ps))
_,trace=_run(model,ps,1,"batch")
(d/"strict-trace.json").write_text(json.dumps(trace))
for key in ("raw_code","chat_system","chat_zh","chat_code"):
 print(key,trace[key])
PY
```

</details>

```bash
ruff check --no-cache .
ruff format --no-cache --check .
python -B -m pytest -q -p no:cacheprovider --tb=short tests/unit/test_batch_drift.py
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
```

Mac 與 WSL 各 7 項指定測試通過。預設套件各 651 passed、1 skipped（缺 M0 fixture）、13 deselected（GPU 標記），Ruff 檢查與格式通過。GPU 證據來自上述獨立重播。

下一步保留穩定的數值基準，測試能讓每一列採用固定加總順序的候選實作，重新驗證 M1、M2 及速度。預設混批仍未達 M2 一致性要求。
