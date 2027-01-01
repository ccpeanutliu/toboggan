# M5-A　DeepSeek 收到的對話正確嗎？要準備多少空間？

## 做了什麼

開始第二個模型 DeepSeek-V4.1-Flash-1214 的純文字工作。新增 `configs/m5.deepseek.toml`、`configs/m5.deepseek.sha256`、`tools/deepseek_preflight.py` 和單元測試。這個離線工具先核對版本和對話格式，再讀檔案目錄試算容量。沒有變更引擎、服務或 M0 的通過條件。

固定[官方版本 8108c1f](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)。用該 revision 的 Hub 檔案資訊核對 14 個小檔的 Git blob 與大小，計算 SHA-256。其餘 48 筆取 LFS 的 SHA-256，尚未讀取分片內容。程式也固定清單本身的摘要。只把清單納入版本控制。

## 為什麼這樣做

M4-K 比較的是 Qwen 0.8B 的兩種執行方式。換模型後，連一段「先問問題、再呼叫工具」的對話都可能有不同的角色標記。若送進去的字串已經不同，後面算出的差異就很難歸因。先用官方事先寫好的對話與預期文字測輸入，再決定要準備什麼硬體。Mac 和 WSL 都只讀本機資料，沒有執行模型倉庫的 Python 程式或真的呼叫工具。

## 過程中發現的事

- [官方對話範例](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe/encoding/tests)第 1、3 組把工具參數保存為 JSON 字串。直接交給模板會失敗。讀成物件並拒絕非物件後，以原本模式套用模板，不另加生成提示。排除有圖片的第 5 組。這個轉換只在檢查工具裡。
- 分詞器詞表共 129,280 個編號，起始和結束為 0、1。補齊用的編號卻是分詞器 1、模型設定 2。單筆未補齊時的成功無法回答混批該怎麼做，保留兩值並回報 `padding_agrees=false`。
- 交叉檢查[模型設定](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/config.json)與推論設定。完整索引含視覺、對齊與多步預測等部分，總計 96,085 個張量，其中 47,589 個是縮放係數。逐一檢查縮放係數有對應權重，以及每層每個路由專家的三組矩陣都有權重和係數。索引記錄資料量 510,286,023,000 B，48 個分片的檔案大小合計 510,296,712,944 B，後者包含檔頭。
- 依[官方推論實作](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/inference/model.py)的 Linear、Expert 與 ParallelEngramEmbedding 試算。每層每個片段選 384 個路由專家中的 6 個，但下一個片段可能選到別人。40 層全部路由專家共有 `40 × 384 × 3 × 5120 × 2304` 個 FP4 數值。Engram 依連續片段查表，共 `(384006168 + 384016682) × 256` 個 FP8 數值。這兩類各另計每 32 值 1 B 的係數。前者共 288,777,830,400 B，後者 202,758,032,400 B，合計約 491.54 GB（十進位）。這是完整資料中的兩項，不可再加到 510.30 GB 上。
- 依 Attention、Compressor、Indexer 計算四種暫存。40 層各留 128 格近文，每格 512 個 BF16。只有第 2、8、14、20 層（從 0 算起）產生共享的壓縮資料和索引鍵。壓縮比依次為 2、2、2、1，每層先對長度除以該比值取整，每格留 512 + 128 個 BF16。另計未湊滿一組時的值與分數，三層各留 `2 × 512 × 2` 個 FP32。全部乘批次大小。沒有把額外預測層計入主幹，也沒有依查詢索引的層數重複計算。

| 每筆預留片段數 | 同時筆數 | 近文 B | 壓縮資料 B | 索引鍵 B | 殘組 B | 合計 MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 1 | 5,242,880 | 20,971,520 | 5,242,880 | 24,576 | 30.02 |
| 32,768 | 8 | 41,943,040 | 671,088,640 | 167,772,160 | 196,608 | 840.19 |
| 1,048,576 | 1 | 5,242,880 | 2,684,354,560 | 671,088,640 | 24,576 | 3,205.02 |

1 MiB 為 1,048,576 B。以上皆為未切分的邏輯容量試算。未涵蓋共享專家等其他權重、運算中間值、工作區、跨卡通訊、複製及對齊。不能據此推定每卡顯存、可用批量或速度。

## 怎麼驗證的

在已安裝專案依賴的環境由 repo 根目錄執行。連網準備機只需從上述固定版本的 `resolve/<revision>/<檔名>` 取清單內非分片檔，保持相對路徑放進 `work/m5a/`。下面第一行列出所需的 14 個檔名。送往隔離環境後由工具先驗摘要。

```bash
awk '!/\.safetensors$/ {print $2}' configs/m5.deepseek.sha256
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for args in "8192 1" "32768 8" "1048576 1"; do
  set -- $args
  python -B -m tools.deepseek_preflight --config configs/m5.deepseek.toml \
    --context "$1" --batch-size "$2" > "work/m5a/$1-$2.json"
done
python -B -m tools.deepseek_preflight --config configs/m5.deepseek.toml --verify-weights
```

Mac 和 WSL 的三份 JSON 各自逐位元組一致。四組官方純文字歷史全部逐字相符，使用 transformers 5.27.0 轉成編號再還原也一致，依序為 548、40、579、101 個片段。官方範例對照的是文字，未提供獨立的編號標準答案。兩台都沒有權重，最後一行預期退出碼 2，輸出 `48 missing, 0 extra`。一般報告的 `weights_verified` 與 `inference_verified` 都是 false。

```bash
python -B -m pytest -p no:cacheprovider -q tests/unit/test_deepseek_preflight.py
python -B -m pytest -p no:cacheprovider -q -rs --tb=short
ruff check --no-cache .
ruff format --no-cache --check .
```

Mac 與 WSL 新增測試各 7 項通過。Mac 全套預設測試 744 通過、1 項因缺 M0 fixture 跳過、24 項 GPU 測試未選取。Mac 的 Ruff 檢查與格式檢查均通過。

## 還沒做與下一步

先確認正式參考執行環境、量化支援與分卡配置。在容量足夠的機器上核對全部分片，用同一段話的單跑和長短混批對照補齊、遮罩與首步輸出。取得可重跑的編號、數值與生成結果後，補 M0 差距報告及標準答案，再動引擎。完整分片驗證、DeepSeek 生成、GPU 顯存及速度仍未驗證，既有 27B 與 vLLM 驗收也未完成。
