from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from streaming_asr.pipeline import FinalTranscript, UtteranceSegment


class AsyncFinalizer:
    """Run stateful transcript post-processing in submission order."""

    def __init__(self, finalize: Callable[[UtteranceSegment], FinalTranscript | None]) -> None:
        self._finalize = finalize
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-postprocess")
        self._pending: deque[Future[FinalTranscript | None]] = deque()
        self._closed = False

    def submit(self, segment: UtteranceSegment) -> None:
        if self._closed:
            raise RuntimeError("Cannot submit work after the finalizer is closed")
        self._pending.append(self._executor.submit(self._finalize, segment))

    def drain_ready(self) -> list[FinalTranscript]:
        results: list[FinalTranscript] = []
        while self._pending and self._pending[0].done():
            result = self._pending.popleft().result()
            if result is not None:
                results.append(result)
        return results

    def close(self) -> list[FinalTranscript]:
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=True)

        results: list[FinalTranscript] = []
        while self._pending:
            result = self._pending.popleft().result()
            if result is not None:
                results.append(result)
        return results
