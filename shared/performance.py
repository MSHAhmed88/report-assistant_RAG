"""How fast one reply was, and how much memory was free. Copied from Local AI Studio, without its log and summary."""
from dataclasses import dataclass
from pathlib import Path

SHORTEST_TIMED = 5  # fewer tokens than this say nothing reliable about speed


@dataclass(frozen=True)
class ReplyStats:
    first_word_seconds: float        # from sending the question to the first word
    tokens: int                      # length of the reply
    tokens_per_second: float | None  # writing speed, not counting the wait; None for very short replies
    read_tokens: int | None          # what Qwen had to read for this reply...
    reused_tokens: int | None        # ...and what it still remembered from the one before
    free_memory_mb: int | None       # in Ubuntu (WSL), where Qwen runs
    ended: str                       # "stop" = finished by itself, "length" = hit the limit, "cut" = stopped early
    model: str | None = None


def measure(asked: float, first: float, last: float, pieces: int, report: dict) -> ReplyStats:
    """Combine our own clock with the report Qwen sends when it finishes.

    A reply that was stopped early has no report. Then count the pieces that arrived instead:
    each one is nearly always one token.
    """
    timings = report.get("timings") or {}
    tokens = timings.get("predicted_n", pieces)
    speed = timings.get("predicted_per_second")
    if speed is None and last > first:
        speed = (pieces - 1) / (last - first)
    return ReplyStats(
        first_word_seconds=round(first - asked, 2),
        tokens=tokens,
        tokens_per_second=round(speed, 1) if speed and tokens >= SHORTEST_TIMED else None,
        read_tokens=timings.get("prompt_n"),
        reused_tokens=timings.get("cache_n"),
        free_memory_mb=free_memory_mb(),
        ended=report.get("finish_reason") or "cut",
        model=report.get("model"),
    )


def free_memory_mb(source: Path = Path("/proc/meminfo")) -> int | None:
    """Memory that programs could still use. Linux only; None elsewhere."""
    try:
        for line in source.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None
