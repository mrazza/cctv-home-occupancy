import asyncio
import logging
import threading
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MAX_SUBSCRIBERS = 16
QUEUE_MAXSIZE = 64


def _enqueue_drop_oldest(queue: asyncio.Queue, item: Tuple[str, Dict[str, Any]]) -> None:
    """Pushes an item into a bounded asyncio.Queue, dropping the oldest entry if full."""
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        pass


class EventBroadcaster:
    """
    Thread-safe fan-out broadcaster bridging synchronous worker threads
    (PipelineOrchestrator, background clip/near-miss threads) to async FastAPI SSE streams.
    """

    def __init__(self, max_subscribers: int = MAX_SUBSCRIBERS, queue_maxsize: int = QUEUE_MAXSIZE):
        self.max_subscribers = max_subscribers
        self.queue_maxsize = queue_maxsize
        self._lock = threading.Lock()
        self._subscribers: Dict[asyncio.Queue, asyncio.AbstractEventLoop] = {}

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> Optional[asyncio.Queue]:
        """Registers a new subscriber queue on the given loop, or returns None if at capacity."""
        with self._lock:
            if len(self._subscribers) >= self.max_subscribers:
                return None
            queue: asyncio.Queue = asyncio.Queue(maxsize=self.queue_maxsize)
            self._subscribers[queue] = loop
            return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        """Removes a subscriber queue from the active set."""
        with self._lock:
            self._subscribers.pop(queue, None)

    def publish(self, event_name: str, data: Dict[str, Any]) -> None:
        """Publishes an event to all active subscribers without blocking the caller."""
        with self._lock:
            items = list(self._subscribers.items())
        if not items:
            return
        message = (event_name, data)
        dead_queues = []
        for queue, loop in items:
            try:
                if loop.is_closed():
                    dead_queues.append(queue)
                    continue
                loop.call_soon_threadsafe(_enqueue_drop_oldest, queue, message)
            except RuntimeError:
                dead_queues.append(queue)
            except Exception as exc:
                logger.debug(f"SSE publish error for event '{event_name}': {exc}")
        if dead_queues:
            with self._lock:
                for q in dead_queues:
                    self._subscribers.pop(q, None)

    def subscriber_count(self) -> int:
        """Returns the current number of registered SSE subscribers."""
        with self._lock:
            return len(self._subscribers)

    def clear(self) -> None:
        """Removes all subscribers (primarily for test isolation)."""
        with self._lock:
            self._subscribers.clear()


event_broadcaster = EventBroadcaster()
