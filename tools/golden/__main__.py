import os
import sys

# 離線規則：單獨執行 golden 時也不連網路。必須在 import transformers 之前設定。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from tools.golden.generate import main  # noqa: E402

sys.exit(main())
