"""Reference kernel：純 PyTorch，CPU 與三種 GPU 都能跑。每個 op 的規格就是這裡的實作。"""

from engine.kernels.reference import attention, gdn, mlp, norm, rope  # noqa: F401
