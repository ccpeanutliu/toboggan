"""M4-D 選用對照。重播連續的 GDN decoder layers，保留 M4-C 逐請求運算。

依 PyTorch 2.15 torch.cuda.graph 的固定地址規則。只供單引擎、單串流、
權重與運算不變的離線推論使用。每次都從本步的 CacheView 搬入並寫回狀態。
"""

from itertools import groupby

import torch

from engine.cache.view import GdnState


def _states(layers, n, cache, scratch):
    # 一次只重播一組，上一組寫回之後，下一組才覆蓋暫存。鍵用組內位置，
    # 同一次重播的不同層、不同請求不能共用。不同形狀或精度也各自配置。
    states = {}
    for offset, layer in enumerate(layers):
        for i in range(n):
            idx = layer.layer_idx
            src = cache.gdn_state(idx, i)
            key = (
                offset,
                i,
                src.conv.shape,
                src.conv.dtype,
                src.recurrent.shape,
                src.recurrent.dtype,
            )
            if key not in scratch:
                scratch[key] = GdnState(torch.zeros_like(src.conv), torch.zeros_like(src.recurrent))
            states[idx, i] = scratch[key]
    return states


class _Block:
    def __init__(self, layers, x, cache, ops, stream, scratch):
        self.input = torch.zeros_like(x)
        n = x.shape[0]
        segments = [(i, i + 1) for i in range(n)]
        self.states = _states(layers, n, cache, scratch)

        def run():
            h = self.input
            for layer in layers:
                # GDN 不讀 RoPE 或 KV。捕捉期間只更新暫存，不能推進真實請求。
                h = layer(h, segments, None, None, self, False, ops)
            return h

        self._capture(run, stream)

    def _capture(self, run, stream):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = run()

    def gdn_state(self, layer, i):
        return self.states[layer, i]

    def replay(self, x, cache):
        self.input.copy_(x)
        pairs = [(cache.gdn_state(*key), buf) for key, buf in self.states.items()]
        for live, buf in pairs:
            buf.conv.copy_(live.conv)
            buf.recurrent.copy_(live.recurrent)
        self.graph.replay()
        for live, buf in pairs:
            live.conv.copy_(buf.conv)
            live.recurrent.copy_(buf.recurrent)
        return self.output


class DecodeGraphs:
    """每個模型只為指定的批次大小建圖。其他形狀走原有 forward。"""

    def __init__(self, sizes, *, shared_state=False):
        if (
            not 1 <= len(sizes) <= 2
            or len(set(sizes)) != len(sizes)
            or not all(type(n) is int and 2 <= n <= 8 for n in sizes)
        ):
            raise ValueError("decode graphs 限 1 到 2 種不重複的批次大小，每種 2 到 8 筆")
        self.sizes = tuple(sizes)
        self.shared_state = shared_state
        self.plans = {}
        self.stream = None
        self._weights = None
        self.replays = 0

    def run(self, layers, x, segments, cos, sin, cache, ops):
        n = len(segments)
        if not torch.is_inference_mode_enabled() or ops is None or n not in self.sizes:
            raise RuntimeError("decode graphs 需要逐請求推論模式")
        if torch.is_autocast_enabled("cuda"):
            raise RuntimeError("decode graphs 不支援 autocast")
        # 圖內保存權重的原始地址。換參數或搬動權重後不可繼續使用原圖。
        weights = tuple((id(p), p.data_ptr()) for p in layers.parameters())
        if self._weights is None:
            self._weights = weights
        elif self._weights != weights:
            raise RuntimeError("decode graphs 的權重已更換，請重新載入模型")
        with torch.cuda.device(x.device):
            current = torch.cuda.current_stream()
            if self.stream is None:
                self.stream = current
            if self.stream != current:
                raise RuntimeError("decode graphs 不可跨串流重播")
            if n not in self.plans:
                self.plans[n] = self._build(layers, x, cache, ops, torch.cuda.Stream())
            result = self._execute(x, segments, cos, sin, cache, ops)
            self.replays += 1
            return result

    def _build(self, layers, x, cache, ops, capture, block_type=_Block):
        # M4-F 只共用同一批次大小的 GDN 暫存。圖、輸入和輸出仍各自持有。
        scratch = {}
        plan = []
        for linear, group in groupby(layers, key=lambda layer: layer.is_linear):
            if linear:
                buffers = scratch if self.shared_state else {}
                plan.append(block_type(list(group), x, cache, ops, capture, buffers))
            else:
                plan.extend(group)
        return plan

    def _execute(self, x, segments, cos, sin, cache, ops):
        for step in self.plans[len(segments)]:
            if isinstance(step, _Block):
                x = step.replay(x, cache)
            else:
                x = step(x, segments, cos, sin, cache, False, ops)
        return x
