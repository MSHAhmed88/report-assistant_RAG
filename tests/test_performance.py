from shared.performance import free_memory_mb, measure


def test_short_reply_has_no_speed():
    stats = measure(asked=10, first=12.5, last=12.6, pieces=2, report={})
    assert stats.first_word_seconds == 2.5 and stats.tokens_per_second is None and stats.ended == "cut"


def test_qwens_own_report_is_used_when_there_is_one():
    timings = {"predicted_n": 40, "predicted_per_second": 12.34, "prompt_n": 900, "cache_n": 100}
    stats = measure(10, 30, 34, 39, {"finish_reason": "stop", "model": "qwen", "timings": timings})
    assert (stats.tokens, stats.tokens_per_second, stats.read_tokens, stats.reused_tokens) == (40, 12.3, 900, 100)
    assert (stats.ended, stats.model) == ("stop", "qwen")


def test_memory(tmp_path):
    file = tmp_path / "meminfo"
    file.write_text("MemTotal: 3000000 kB\nMemAvailable:    2097152 kB\n")
    assert free_memory_mb(file) == 2048
    assert free_memory_mb(tmp_path / "missing") is None
