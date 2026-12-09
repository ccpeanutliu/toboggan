# Gap report：vLLM 在各 GPU 上的實際狀況

**尚未執行。** 這份文件要等 M0 在 GPU 環境跑完、報告帶回 `reports/` 之後，用下面的指令產生：

```bash
make gap-report
```

在那之前，「vLLM 在 A100 上跑不了 Qwen4」只是從官方文件推測的，不是實測結果：

- vLLM 的 Qwen4 day-0 文章與 recipe 列出的 NVIDIA 硬體是 Blackwell 與 Hopper，沒有提到 A100、Ampere 或 SM80。
- 文章說 NVFP4 KV cache 支援 SM89、SM90、SM10x、SM12x。A100 是 SM80。
- 沒有任何來源說 vLLM 在 A100 上「不能」跑；文件只是沒有列。

如果實測發現 vLLM 在 A100 上已經能跑兩個模型，專案的優先順序要重新評估（計畫第 12 節）。

執行方式見 [m0-runbook.md](m0-runbook.md)。
