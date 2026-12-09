# 2026-12-09：M1 reference engine（先對替身模型 Qwen3.5-0.8B）

## 做了什麼

Owner 決定不等 GPU 環境的 gap report，先用和 Qwen3.8-27B 同架構的小模型 Qwen3.5-0.8B 開始 M1（記在 [AGENTS.md](../../AGENTS.md)）。這一篇包含兩件事：

1. **替身模型的 golden。** 從 Hugging Face 下載 `Qwen/Qwen3.5-0.8B`（Apache-2.0，權重 1.75 GB，sha256 對過 Hub），放在 repo 外的 `~/models/Qwen3.5-0.8B`。用 M0 的 `tools/golden` 在 CPU 上產生 fp32 與 bf16 兩份 golden，設定檔是 `configs/proxy.qwen3_5_0_8b.toml`。golden 放在 `work/`，不進 repo。
2. **M1 的 reference engine。** 計畫 M1 列的項目都有了：
   - `engine/kernels/registry.py`：kernel registry。每個 op 一定要有 reference；加速版要宣告架構。
   - `engine/kernels/reference/`：attention、GDN 的 chunk（prefill）與單步（decode）、causal conv1d、RMSNorm、gated RMSNorm、partial RoPE、SwiGLU。
   - `engine/models/qwen3_8.py` 與 `engine/models/layers/`：Qwen3.8 的 model file，只透過 `K.<op>` 呼叫運算。
   - `engine/loader/safetensors.py`：權重 loader。
   - `engine/models/config.py`：讀 config.json，不認得的 key 直接報錯。
   - `engine/cache/`：`CacheSpec`，以及 M1 用的單一 sequence cache（M2 換成 paged KV 加 state slot）。
   - `engine/core/sequence.py`（`Batch`）、`engine/core/greedy.py`（M1 驗收用的 greedy）。
   - `engine/frontend/tokenizer.py`：tokenizer 與 chat template。
   - `tools/layerdiff/`：逐層比對 engine 與 golden。

## 為什麼這樣做

- **替身模型。** Qwen3.5-0.8B 的 `model_type` 就是 `qwen3_5`，結構和 27B 一樣（每 3 層 GDN 配 1 層 gated attention、attention 有 output gate、partial RoPE 0.25、同一個 tokenizer），只是維度小。它測不到兩件事：GDN 的 value head 比 key head 多的分組（0.8B 是 16 對 16，27B 是 16 對 48），以及不共用 lm_head（0.8B 共用）。這兩件事由 tiny-config 測試補上：tiny 模型的 GDN 是 4 對 12，並分別測了共用與不共用。
- **數值照抄 HF，不自己推導。** 每個 kernel 都從 transformers 5.27.0 的原始碼移植（來源寫在 docstring 與 [THIRD_PARTY.md](../../THIRD_PARTY.md)），連 dtype 轉換的位置都照抄。例如 RMSNorm 在 fp32 乘 `(1 + weight)` 才轉回 bf16；gated RMSNorm 先轉回 bf16 乘 weight，再乘 fp32 的 `silu(gate)`。這樣 bf16 下的捨入才會和 golden 一致。
- **唯一刻意不照抄的是 causal conv1d。** HF 用 `F.conv1d(groups=C)`，在 CPU 上會被拆成 C 次小卷積（見下一節）。engine 改用 unfold 加乘加，在 fp32 累加後轉回 weight 的 dtype。fp32 下和 HF 的相對誤差 < 1e-6。
- **模組名稱和 checkpoint 相同。** loader 只要去掉 `model.language_model.`（VLM 格式）或 `model.`（純文字格式）就能對上參數名稱。layerdiff 也靠這些名稱掛 hook，key 和 golden 一樣。
- **Loader 寧可報錯也不略過。** 缺參數、多參數、形狀不合都直接停。刻意不載入的只有 vision encoder（`model.visual.`）、MTP（`mtp.`，M6 才做）、以及共用權重時 checkpoint 另存的 `lm_head.weight`，數量寫在 `LoadReport`。
- **Config 只接受認得的 key。** 新 checkpoint 多一個會改變計算的設定時要停下來，不能默默算錯。HF 沒有讀、但我們依賴其值的 key（`attn_output_gate`、`mamba_ssm_dtype`、`mlp_only_layers`、`output_gate_type`）限制成目前看過的值。27B 的 config.json 用這個 parser 讀過，沒有不認得的 key。
- **模型在 meta device 上建構，再用 `load_state_dict(assign=True)` 放進真的權重。** 27B 在 bf16 下有 54 GB，不能先配一份隨機權重再覆蓋。
- **M1 的 cache 只做兩個動作**（`append_kv`、`gdn_state`），M2 換成 CacheManager 時 model file 不用改。GDN 的 state 不能倒退，所以 forward 會檢查 batch 的起始位置等於 cache 已有的位置數。
- **Frontend 直接用 transformers 的 tokenizer。** HF 5.27.0 的 `apply_chat_template` 除了 jinja 的設定，還會處理使用者文字裡的控制 token，自己重寫容易不一致。是否在 M3 換掉記在 open-questions。
- **`Model.forward` 多了 `all_positions` 參數。** 計畫的介面只回傳最後位置的 hidden；layerdiff 需要每個位置的 final hidden 來比 top-1，所以加了這個開關，預設行為照計畫。

## 過程中發現的事

- **GDN state 比計畫估的大一倍。** 27B 每條 sequence 的 GDN state 是 146.8 MiB（recurrent state 是 fp32，每層 `[48, 128, 128]`），計畫估 75 MB。計畫裡「32 個 state slot 約 2.4 GB」要改成約 4.6 GiB。細節在 [open-questions.md](../open-questions.md) 的「寫 M1 時查到的」。
- **HF 的 golden 在 CPU 上很慢。** 0.8B 每個 prompt（生成 256 token）要 5 分鐘以上。用 `torch.profiler` 看，68% 的時間在 `aten::_slow_conv2d_forward`：每個 decode token 有約 44 萬次小卷積。golden 必須用 HF 的參考路徑，所以沒有改它，只是讓 fp32 與 bf16 兩份平行跑。engine 同一個 prompt 約 20 秒。
- **純文字時 interleaved mrope 就是一維 RoPE。** 三組 position id 相同，交錯拼回去不變。測試裡和 HF 逐位元相同。
- **Golden 的 top-k 存的是每個位置，不只是存下 hidden 的位置。** 第一版 layerdiff 搞錯，長 prompt 時形狀對不上；改成分段算每個位置的 top-1，和 golden 一樣用 `topk` 取（同分時的選法一致）。
- **`output_gate_type: "swish"` 指的是 GDN gated norm 的 silu**，HF 寫死在 `Qwen3_5RMSNormGated`；attention 的 gate 一律是 sigmoid。第一版的註解寫錯了，已更正。
- **0.8B 的 repo 沒有 `generation_config.json`**，eos 只有 config 裡的 248044。

## 審查後的修改

code-reviewer 審查了這一批（審查者的環境擋掉了 `uv`，所以它沒有跑測試，結論來自逐行對照 HF 原始碼）。它確認移植的算法、dtype 轉換、state 處理和 HF 一致，另外指出的問題處理如下：

- **必修：`partial_rotary_factor` 缺少時預設成 1.0。** HF 的 `Qwen3_5TextConfig` 預設 0.25，config 沒寫時會默默轉錯維度。改成照 HF 的預設（`head_dim` 也照 HF 預設 256），其餘決定形狀的 key 缺少時直接報錯。
- **必修：layerdiff 同一層的子模組照字母排序**，`self_attn` 錯時會回報成 `mlp`。改成照執行順序，並加了測試（只讓 `self_attn` 和它的下游出錯，斷言回報 `self_attn`）。
- **必修：golden 不完整時 layerdiff 仍顯示全部通過。** 改成預設要有全部 20 個 prompt，缺的列在報告與終端機，結束碼 1；`--allow-partial` 才放行。
- **建議，已採用：**
  - 逐位置相對誤差的最大值也納入判定（局部錯誤不會被平均稀釋）。
  - golden 的 top-1 與 top-2 差距在 `tie_margin` 以內的不一致算同分；greedy 分歧點上 engine 的兩個候選差距在 `tie_margin` 以內算「同分分歧」。
  - 單一 prompt 出錯時記錄下來繼續，結束碼 2。
  - golden 的 dtype 和這次不同時報結構錯誤。
  - layerdiff 也檢查 engine 的 tokenizer 產生的 id 等於 golden 的 input_ids。
  - forward 中途失敗時把 cache 標成不能再用（GDN state 已部分更新）。
  - 共用權重的模型若 checkpoint 另存了不同的 `lm_head.weight` 就報錯。
  - 加速 kernel 註冊時必須宣告架構。
  - `~` 展開改到實際被讀的 `golden.tokenizer_path` 與 `run.extra_mounts`。
- **待確認的兩點，實測結果：**
  - bf16 的 causal conv1d 和 HF 的 `F.conv1d` 在 CPU 上逐位元相同（6144 通道，T=1 與 T=37），測試改成逐位元比對。
  - HF `generate()` 在 decode 時 attention mask 是 None，走 `enable_gqa`（不是 `pack_gqa`），和 engine 相同。用 monkeypatch 計數確認：`{'pack': 0, 'gqa': 10, 'repeat': 0}`。
  - GPU 上 cuDNN 的 conv 是否逐位元相同：未驗證。

## 怎麼驗證的

（20 個 prompt 的 golden 跑完後補上完整結果。）

## 還沒做、接下來要做的

- 27B 的 golden、gap report、GPU 上的驗收（A100、H100）。補上之前 M1 不算完成。
- bf16 真實權重的容忍值：計畫說在 M1 依實測調整後寫死在測試裡。
- M2：Sequence、Scheduler、CacheManager（paged KV、state slot、snapshot 與 restore）、Sampler、engine loop。
