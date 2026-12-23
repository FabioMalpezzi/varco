"""Opt-in batching for independent, fixed-length continuations in one model process."""
import math
from concurrent.futures import Future
from dataclasses import dataclass
from queue import Full
from threading import TIMEOUT_MAX, Condition, Thread, current_thread
from time import monotonic


@dataclass
class _Request:
    ids: tuple
    tokens: int
    deadline: float
    future: Future


class TokenBatcher:
    """One worker calls generate(rows, tokens) for compatible requests, oldest first.

    The callback must return one continuation per row, in order. All requests
    share the same model and decoding settings. Use a context manager to drain
    pending work and join the worker. Future callbacks run on the worker and
    must not wait for another request.
    """

    def __init__(self, generate, *, max_batch=4, wait_ms=2, capacity=64):
        if not callable(generate):
            raise TypeError("generate must be callable")
        if type(max_batch) is not int or type(capacity) is not int or not 1 <= max_batch <= capacity:
            raise ValueError("expected 1 <= max_batch <= capacity")
        if not math.isfinite(wait_ms) or not 0 <= wait_ms / 1000 <= TIMEOUT_MAX:
            raise ValueError("invalid wait_ms")
        self._vocab = self._context = None
        self._generate = generate
        self._limit = max_batch
        self._wait = wait_ms / 1000
        self._capacity = capacity
        self._ready = Condition()
        self._pending = []
        self._closed = False
        self._worker = Thread(target=self._run, name="varco-batch", daemon=True)
        self._worker.start()

    @classmethod
    def greedy(cls, model, *, pad_token_id, **options):
        """Use an eval-mode, decoder-only Transformers model with unpadded input IDs."""
        import torch

        if model.training or model.config.is_encoder_decoder:
            raise ValueError("expected a decoder-only model in eval mode")

        @torch.no_grad()
        def generate(rows, tokens):
            inputs = torch.tensor(rows, dtype=torch.long, device=model.device)
            output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                    min_new_tokens=tokens, max_new_tokens=tokens, do_sample=False,
                                    num_beams=1, num_return_sequences=1, return_dict_in_generate=False,
                                    pad_token_id=pad_token_id)
            return output.cpu()[:, inputs.size(1):].tolist()

        vocab = model.get_input_embeddings().num_embeddings
        context = getattr(model.config, "max_position_embeddings", None)
        if type(pad_token_id) is not int or not 0 <= pad_token_id < vocab:
            raise ValueError("pad_token_id is outside the vocabulary")
        batcher = cls(generate, **options)
        batcher._vocab, batcher._context = vocab, context
        return batcher

    def submit(self, ids, tokens):
        """Return a Future of continuation IDs. Raise queue.Full if the waiting queue is full."""
        ids = tuple(ids)
        if not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("expected a nonempty sequence of nonnegative token IDs")
        if type(tokens) is not int or tokens < 1:
            raise ValueError("tokens must be a positive integer")
        # Reject malformed inputs before they can fail another request in the same batch.
        if self._vocab is not None and max(ids) >= self._vocab:
            raise ValueError("token ID is outside the vocabulary")
        if self._context is not None and len(ids) + tokens > self._context:
            raise ValueError("prompt and continuation exceed the model context")
        with self._ready:
            if self._closed:
                raise RuntimeError("batcher closed")
            if len(self._pending) >= self._capacity:
                self._discard_cancelled()
                if len(self._pending) >= self._capacity:
                    raise Full
            future = Future()
            self._pending.append(_Request(ids, tokens, monotonic() + self._wait, future))
            self._ready.notify()
            return future

    def _discard_cancelled(self):
        # Notify concurrent.futures.wait as well as callers of Future.result.
        live = []
        for r in self._pending:
            if r.future.cancelled():
                r.future.set_running_or_notify_cancel()
            else:
                live.append(r)
        self._pending = live

    def _take(self):
        with self._ready:
            while True:
                self._discard_cancelled()
                if not self._pending:
                    if self._closed:
                        return None
                    self._ready.wait()
                    continue
                first = self._pending[0]
                batch, rest = [], []
                for r in self._pending:
                    if len(batch) < self._limit and len(r.ids) == len(first.ids) and r.tokens == first.tokens:
                        batch.append(r)
                    else:
                        rest.append(r)
                # Queueing behind an earlier generation already counts towards this deadline.
                delay = first.deadline - monotonic()
                if not self._closed and len(batch) < self._limit and delay > 0:
                    self._ready.wait(delay)
                    continue
                self._pending = rest
                return [r for r in batch if r.future.set_running_or_notify_cancel()]

    def _run(self):
        while True:
            batch = self._take()
            if batch is None:
                return
            if not batch:
                continue
            try:
                tokens = batch[0].tokens
                rows = [tuple(row) for row in self._generate([r.ids for r in batch], tokens)]
                if len(rows) != len(batch) or any(len(row) != tokens for row in rows):
                    raise ValueError("generator returned the wrong number of rows or tokens")
            except Exception as error:
                for r in batch:
                    r.future.set_exception(error)
            else:
                for r, row in zip(batch, rows):
                    r.future.set_result(row)

    def close(self):
        with self._ready:
            self._closed = True
            self._ready.notify()
        if current_thread() is not self._worker:
            self._worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
