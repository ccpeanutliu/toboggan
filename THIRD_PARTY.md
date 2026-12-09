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
- 改動：拿掉 batch 維度（輸入是單一 sequence 攤平後的 `[T, ...]`）；運算改成透過 kernel registry 呼叫；causal conv1d 改用 unfold 加乘加（數學相同，CPU 上快很多）；拿掉訓練、多模態與 HF cache 相關的程式。演算法與 dtype 轉換沒有改。
