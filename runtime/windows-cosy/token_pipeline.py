"""Run native AR ahead of the acoustic consumer, passing only CPU codec IDs."""
from contextlib import closing, contextmanager
from queue import Queue, Full
from threading import Event, Thread

import torch


@contextmanager
def produce_tokens(factory, ar_stream):
    queue = Queue(maxsize=64)
    cancel = Event()
    end = object()
    failure = []
    ar_stream.wait_stream(torch.cuda.current_stream(ar_stream.device))

    def offer(item):
        while not cancel.is_set():
            try:
                queue.put(item,timeout=.05)
                return True
            except Full:
                continue
        return False

    def produce():
        try:
            with torch.inference_mode(), torch.cuda.stream(ar_stream), closing(factory()) as source:
                for value in source:
                    if not offer(value):
                        break
        except BaseException as exc:
            failure.append(exc)
        finally:
            offer(end)

    def consume():
        while True:
            value = queue.get()
            if value is end:
                if failure:
                    raise failure[0]
                return
            yield value

    thread = Thread(target=produce,name="speech-token-producer")
    thread.start()
    try:
        yield consume()
    finally:
        cancel.set()
        thread.join()
        ar_stream.synchronize()
