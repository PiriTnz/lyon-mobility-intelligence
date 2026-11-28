"""Hard wall-clock budgets for the app's synchronous provider interfaces."""
from queue import Empty, Queue
from threading import BoundedSemaphore, Thread


class ProviderDeadline(TimeoutError):
    pass


class ProviderBusy(OSError):
    pass


class ProviderCalls:
    def __init__(self, max_workers):
        self.slots = BoundedSemaphore(max_workers)

    def run(self, timeout, operation):
        if not self.slots.acquire(blocking=False):
            raise ProviderBusy("Provider capacity reached")
        outcome = Queue(maxsize=1)

        def call():
            try:
                result = (True, operation())
            except Exception as exc:
                result = (False, exc)
            finally:
                self.slots.release()
            outcome.put(result)

        try:
            Thread(target=call, daemon=True).start()
        except RuntimeError:
            self.slots.release()
            raise
        try:
            success, value = outcome.get(timeout=timeout)
        except Empty:
            # Keep the slot until the timed-out worker exits, even during DNS.
            raise ProviderDeadline("Provider wall-clock deadline exceeded") from None
        if not success:
            raise value
        return value


GEMINI_CALLS = ProviderCalls(4)
OLLAMA_CALLS = ProviderCalls(1)
