"""Prometheus metrics。名稱、label、bucket 照 vLLM v0.35.0（vllm/v1/metrics/loggers.py、buckets.py），
本引擎專屬的用 `llm_engine:` 前綴（計畫第 9 節）。

label 和 vLLM 相同：`model_name`（第一個 served name）、`engine`（"0"）。只做計畫要求的與 M3 用得到的；
prefix cache 的查詢與命中以 token 為單位，另列請求次數。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from engine.cache.prefix import PrefixStats

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


@dataclass(frozen=True)
class EngineStats:
    running: int
    waiting: int
    kv_usage: float  # 0..1
    state_slot_usage: float  # 0..1
    preemptions: int  # 累計
    prefix: PrefixStats = field(default_factory=PrefixStats)
    prefix_entries: int = 0
    prefix_max_entries: int = 0
    prefix_interval: int = 0
    prefix_state_bytes: int = 0


# vllm/v1/metrics/buckets.py
REQUEST_LATENCY = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0,
                   120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0]  # fmt: skip
TTFT = [0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
        20.0, 40.0, 80.0, 160.0, 640.0, 2560.0]  # fmt: skip
ITL = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0,
       40.0, 80.0]  # fmt: skip
FINISH_REASONS = ("stop", "length", "abort", "error", "repetition")


def build_1_2_5_buckets(max_value: int) -> list[int]:
    """vllm/v1/metrics/buckets.py 的 1-2-5 序列，到 max_value 為止。"""
    out, exp = [], 0
    while True:
        for m in (1, 2, 5):
            v = m * 10**exp
            if v > max_value:
                return out
            out.append(v)
        exp += 1


class Metrics:
    def __init__(self, model_name: str, max_model_len: int):
        self.registry = CollectorRegistry()
        r, labels = self.registry, ["model_name", "engine"]
        self._lv = (model_name, "0")
        tokens = build_1_2_5_buckets(max_model_len)

        def gauge(name, doc):
            return Gauge(name, doc, labels, registry=r, multiprocess_mode="mostrecent").labels(
                *self._lv
            )

        def counter(name, doc):
            return Counter(name, doc, labels, registry=r).labels(*self._lv)

        def hist(name, doc, buckets):
            return Histogram(name, doc, labels, buckets=buckets, registry=r).labels(*self._lv)

        self.running = gauge(
            "vllm:num_requests_running", "Number of requests in model execution batches."
        )
        self.waiting = gauge(
            "vllm:num_requests_waiting", "Number of requests waiting to be processed."
        )
        self.kv_usage = gauge(
            "vllm:kv_cache_usage_perc", "KV-cache usage. 1 means 100 percent usage."
        )
        self.preemptions = counter(
            "vllm:num_preemptions", "Cumulative number of preemption from the engine."
        )
        self.prompt_tokens = counter("vllm:prompt_tokens", "Number of prefill tokens processed.")
        self.generation_tokens = counter(
            "vllm:generation_tokens", "Number of generation tokens processed."
        )
        success = Counter(
            "vllm:request_success",
            "Count of successfully processed requests.",
            [*labels, "finished_reason"],
            registry=r,
        )
        self.success = {reason: success.labels(*self._lv, reason) for reason in FINISH_REASONS}
        self.req_prompt = hist(
            "vllm:request_prompt_tokens", "Number of prefill tokens processed.", tokens
        )
        self.req_gen = hist(
            "vllm:request_generation_tokens", "Number of generation tokens processed.", tokens
        )
        self.req_max_tokens = hist("vllm:request_params_max_tokens", "Histogram of the max_tokens request parameter.", tokens)  # fmt: skip
        self.ttft = hist(
            "vllm:time_to_first_token_seconds", "Histogram of time to first token in seconds.", TTFT
        )
        self.itl = hist(
            "vllm:inter_token_latency_seconds", "Histogram of inter-token latency in seconds.", ITL
        )
        self.e2e = hist("vllm:e2e_request_latency_seconds", "Histogram of e2e request latency in seconds.", REQUEST_LATENCY)  # fmt: skip
        self.queue = hist("vllm:request_queue_time_seconds", "Histogram of time spent in WAITING phase for request.", REQUEST_LATENCY)  # fmt: skip
        self.inference = hist("vllm:request_inference_time_seconds", "Histogram of time spent in RUNNING phase for request.", REQUEST_LATENCY)  # fmt: skip
        # 本引擎專屬
        self.state_usage = Gauge(
            "llm_engine:state_slot_usage_perc",
            "GDN state slot usage. 1 means 100 percent usage.",
            labels,
            registry=r,
        ).labels(*self._lv)
        # vllm/v1/metrics/loggers.py:861-873：佇列滿了被拒絕（503）。vLLM 兩個 reason 都先建立
        admission = Counter(
            "vllm:admission_rejections",
            "Number of admission attempts rejected by a queue limit, by reason.",
            ["model_name", "reason"],
            registry=r,
        )
        self.rejected = admission.labels(model_name, "max_num_queued_reqs")
        admission.labels(model_name, "max_num_queued_tokens")
        self._seen_preemptions = 0
        # vllm/v1/metrics/loggers.py v0.35.0:622-638 counts tokens, not requests.
        self._prefix_counters = {
            "queried_tokens": counter("vllm:prefix_cache_queries", "Prompt tokens queried."),
            "reused_tokens": counter("vllm:prefix_cache_hits", "Prompt tokens actually restored."),
            "lookups": counter("llm_engine:prefix_cache_lookups", "Request prefix lookups."),
            "hits": counter("llm_engine:prefix_cache_requests_hit", "Successful prefix lookups."),
            "saves": counter("llm_engine:prefix_cache_saves", "Checkpoints saved."),
            "evictions": counter("llm_engine:prefix_cache_evictions", "Checkpoints evicted."),
            "save_seconds": counter(
                "llm_engine:prefix_cache_save_seconds", "Host time saving checkpoints."
            ),
            "restore_seconds": counter(
                "llm_engine:prefix_cache_restore_seconds", "Host time restoring checkpoints."
            ),
        }
        self._seen_prefix = PrefixStats()
        self.prefix_entries = gauge("llm_engine:prefix_cache_entries", "Resident checkpoints.")
        self.prefix_limit = gauge("llm_engine:prefix_cache_max_entries", "Maximum checkpoints.")
        self.prefix_interval = gauge(
            "llm_engine:prefix_cache_interval_tokens", "Tokens between checkpoints."
        )
        self.prefix_state_bytes = gauge(
            "llm_engine:prefix_cache_state_bytes",
            "Resident checkpoint state in bytes, excluding shared KV pages.",
        )

    def observe_request(
        self, times, reason: str, num_prompt: int, num_output: int, max_tokens: int
    ) -> None:
        """request 結束時記一次（在 asyncio thread 上）。times 是 async_engine.RequestTimes。"""
        self.success.get(reason, self.success["error"]).inc()
        self.prompt_tokens.inc(num_prompt)
        self.generation_tokens.inc(num_output)
        self.req_prompt.observe(num_prompt)
        self.req_gen.observe(num_output)
        self.req_max_tokens.observe(max_tokens)
        if times.first_token is not None:
            self.ttft.observe(times.first_token - times.arrival)
        tt = times.token_times
        for a, b in zip(tt, tt[1:], strict=False):
            self.itl.observe(b - a)
        end = times.finished if times.finished is not None else (tt[-1] if tt else None)
        if end is not None:
            self.e2e.observe(end - times.arrival)
        if times.first_scheduled is not None:
            self.queue.observe(times.first_scheduled - times.arrival)
            if end is not None:
                self.inference.observe(end - times.first_scheduled)

    def render(self, stats: EngineStats) -> bytes:
        """/metrics：先更新 gauge 再輸出。"""
        self.running.set(stats.running)
        self.waiting.set(stats.waiting)
        self.kv_usage.set(stats.kv_usage)
        self.state_usage.set(stats.state_slot_usage)
        if stats.preemptions > self._seen_preemptions:
            self.preemptions.inc(stats.preemptions - self._seen_preemptions)
            self._seen_preemptions = stats.preemptions
        self.prefix_entries.set(stats.prefix_entries)
        self.prefix_limit.set(stats.prefix_max_entries)
        self.prefix_interval.set(stats.prefix_interval)
        self.prefix_state_bytes.set(stats.prefix_state_bytes)
        for name, counter in self._prefix_counters.items():
            current = getattr(stats.prefix, name)
            previous = getattr(self._seen_prefix, name)
            if current > previous:
                counter.inc(current - previous)
                setattr(self._seen_prefix, name, current)
        return generate_latest(self.registry)
