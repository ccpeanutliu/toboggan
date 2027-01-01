# 第三方程式碼

從其他專案移植或改寫的程式碼記在這裡（[AGENTS.md](AGENTS.md) 第 8 條）。移植過來的檔案開頭保留原始的版權聲明。

## Hugging Face transformers

- 來源：`transformers==5.27.0`（PyPI），`src/transformers/models/qwen3_5/modeling_qwen3_5.py`、`src/transformers/integrations/sdpa_attention.py`
- 原始版權：Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
- 授權：Apache License 2.0，<https://www.apache.org/licenses/LICENSE-2.0>
- 移植到本 repo 的檔案：
  - `engine/kernels/reference/gdn.py`：`causal_conv1d_fn`、`causal_conv1d_update`、`torch_chunk_gated_delta_rule`、`torch_recurrent_gated_delta_rule`、`l2norm`
  - `engine/kernels/reference/norm.py`：`Qwen3_5RMSNorm`、`Qwen3_5RMSNormGated`
  - `engine/kernels/reference/rope.py`：`Qwen3_5TextRotaryEmbedding`、`apply_rotary_pos_emb`
  - `engine/kernels/reference/attention.py`：`sdpa_attention_forward` 的參數選擇
  - `engine/kernels/reference/mlp.py`、`engine/models/qwen3_8.py`、`engine/models/layers/gdn.py`、`engine/models/layers/attention.py`：`Qwen3_5MLP`、`Qwen3_5DecoderLayer`、`Qwen3_5TextModel`、`Qwen3_5GatedDeltaNet`、`Qwen3_5Attention` 的 forward
- 改動：拿掉 batch 維度（輸入是所有 sequence 攤平後的 `[total_tokens, ...]`，attention 與 GDN 逐條 sequence 處理）；運算改成透過 kernel registry 呼叫；causal conv1d 改用 unfold 加乘加（數學相同，CPU 上快很多）；拿掉訓練、多模態與 HF cache 相關的程式。演算法與 dtype 轉換沒有改。

## vLLM

- 來源：`vllm-project/vllm` 的 tag `v0.35.0`（GitHub），`vllm/v1/sample/ops/topk_topp_sampler.py`、`vllm/v1/worker/gpu/sample/penalties.py`、`vllm/v1/worker/gpu/sample/min_p.py`、`vllm/v1/worker/gpu/sample/sampler.py`、`vllm/sampling_params.py`
- 原始版權：Copyright contributors to the vLLM project
- 授權：Apache License 2.0，<https://www.apache.org/licenses/LICENSE-2.0>
- 移植到本 repo 的檔案：
  - `engine/core/sampler.py`：`apply_top_k_top_p_pytorch`（改寫成單一列）；penalty（`_penalties_kernel`）與 min_p（`_min_p_kernel`）的運算語意，從 Triton 改寫成 PyTorch；處理順序照 `Sampler.apply_sampling_params`
  - `engine/core/sequence.py`：`SamplingParams` 的 temperature 下限（`_MAX_TEMP`）、greedy 門檻（`_SAMPLING_EPS`）、`seed=-1` 的處理
- 改動：逐條 sequence 計算；亂數改用每條 sequence 自己的 `torch.Generator`（vLLM 用 seed、位置與 token 算 murmur3 雜湊亂數）。
- M3 另外移植（同一個 tag；檔案開頭保留 SPDX 版權標示）：
  - `engine/server/schema_coerce.py`：`vllm/tool_parsers/utils.py` 的 `_is_json_finite`、`extract_types_from_schema`、`_TYPE_ALIASES`、`coerce_to_schema_type`（照抄）；`vllm/parser/engine/parser_engine.py` 的 `_coerce_value`、`_coerce_dict`、`_fix_arg_types`（改成模組層函式）；`find_tool_properties` 簡化成只認 OpenAI chat 的 tool 格式
  - `engine/server/output.py`：`vllm/v1/engine/detokenizer.py` 的 `get_decode_stream_seed`、`check_stop_strings`（照抄），以及 `BaseIncrementalDetokenizer` / `FastIncrementalDetokenizer` 的處理流程（只留本引擎用到的部分）
  - `engine/server/messages.py`：`vllm/renderers/chat_utils/chat_message.py` 的 `_postprocess_messages` 與 `parse_chat_message_content` 裡純文字的部分
  - `engine/server/parser.py`：`vllm/parser/qwen3.py` 的 `_PARAM_RE`、`_trim_wrapping_newlines`、參數轉 JSON 的方式與狀態轉移表。其餘（整個 parser 的流程）是依 vLLM 的行為另寫的，不是移植

## Muse Glimmer 文字運算

- 來源為 `transformers==5.27.0` 的 `src/transformers/models/muse_glimmer/modeling_muse_glimmer.py`，由 `modular_muse_glimmer.py` 產生。
- Copyright 2026 the HuggingFace Team. All rights reserved.
- [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- `engine/kernels/reference/muse.py` 沿用正規化、位置旋轉、注意力投影、閘門、前饋和輸出分數的運算順序。改用純文字權重表、單筆輸入與獨立的運算函式，省略訓練、視覺輸入與 HF 快取。
- `engine/kernels/reference/muse_attention.py` 依相同來源的 repeat_kv、eager_attention_forward 與 `masking_utils.py` 的 sliding_window_overlay，按查詢區段建立絕對位置遮罩。
- `engine/models/muse.py` 參照相同版本的 MuseGlimmerModel、MuseGlimmerTextModel 與 MuseGlimmerForConditionalGeneration，以本引擎的單筆與分頁快取重寫文字推論，保留特殊編號在嵌入前的處理。
