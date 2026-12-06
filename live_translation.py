"""Bounded, in-memory live sign windows and background recurrent inference."""
from collections import deque
import threading
import time
import numpy as np
from hospital_model import DISPLAY
from recurrent_model import RecurrentModel


class LiveTranslator:
    def __init__(self, model=None, start_worker=True):
        self.model = model
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.closed = False
        self.frames = deque(maxlen=90)
        self.words = deque(maxlen=30)
        self.last_hand = None
        self.last_sample = -float("inf")
        self.last_request = -float("inf")
        self.pending = None
        self.generation = 0
        self.candidate, self.repeats, self.last_word = None, 0, None
        self.result = {"label": "Waiting for hands", "score": 0.0, "error": None, "inference_ms": 0.0}
        self.thread = None
        if start_worker:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _reset_window(self):
        self.frames.clear()
        self.pending = None
        self.generation += 1
        self.candidate, self.repeats, self.last_word = None, 0, None
        self.result.update(label="Waiting for hands", score=0.0)
        self.last_hand = None
        self.last_sample = -float("inf")
        self.last_request = -float("inf")

    def clear(self):
        with self.lock:
            self.words.clear()
            self._reset_window()

    def next_sign(self):
        """Start a fresh sign window without erasing the accepted transcript."""
        with self.lock:
            self._reset_window()

    def feed(self, groups, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            if self.closed:
                return
            present = groups["left_hand"] is not None or groups["right_hand"] is not None
            if present:
                self.last_hand = now
            elif self.last_hand is None or now - self.last_hand >= 0.5:
                self._reset_window()
                return
            if now - self.last_sample + 1e-6 < 1 / 15:
                return
            self.last_sample = now
            self.frames.append({"elapsed_seconds": now, **groups})
            while self.frames and now - self.frames[0]["elapsed_seconds"] > 2.5:
                self.frames.popleft()
            if len(self.frames) < 8 or now - self.frames[0]["elapsed_seconds"] < 1.2:
                self.result["label"] = "Gathering sign (keep signing)"
                return
            if now - self.last_request >= 0.3:
                self.last_request = now
                self.pending = (list(self.frames), self.generation)
                self.wake.set()

    def _accept(self, probabilities):
        order = np.argsort(probabilities)
        index = int(order[-1])
        score = float(probabilities[index])
        # These are heuristics, not calibrated unknown-sign rejection.
        if score < 0.70 or score - float(probabilities[order[-2]]) < 0.20:
            self.candidate, self.repeats = None, 0
            self.result.update(label="Uncertain - complete one supported sign", score=score)
            return
        labels = getattr(self.model, "display_labels", DISPLAY)
        word = labels[index]
        self.repeats = self.repeats + 1 if self.candidate == word else 1
        self.candidate = word
        self.result.update(label=f"Checking: {word}" if self.repeats < 3 else word, score=score)
        if self.repeats >= 3 and self.last_word != word:
            self.words.append(word)
            self.last_word = word

    def _run(self):
        try:
            if self.model is None:
                self.model = RecurrentModel()
        except Exception as error:
            with self.lock:
                self.result["error"] = f"RNN unavailable: {error}"
            return
        while True:
            self.wake.wait()
            with self.lock:
                self.wake.clear()
                if self.closed:
                    return
                work, self.pending = self.pending, None
            if work is None:
                continue
            frames, generation = work
            started = time.monotonic()
            try:
                probabilities = self.model.predict(frames)
                with self.lock:
                    if generation == self.generation and not self.closed:
                        self._accept(probabilities)
                        self.result.update(error=None, inference_ms=(time.monotonic() - started) * 1000)
            except Exception as error:
                with self.lock:
                    self.result["error"] = f"Live prediction failed: {error}"

    def status(self):
        with self.lock:
            return {**self.result, "text": " · ".join(self.words)}

    def close(self):
        with self.lock:
            self.closed = True
            self.pending = None
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=2)
