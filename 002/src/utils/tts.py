"""Text-to-speech output for assistive mode.

Uses macOS `say` command for zero-dependency TTS.
Speaks letters as they're confirmed and words when completed.
Runs speech in a background thread to avoid blocking the pipeline.
"""

import logging
import platform
import subprocess
import threading
from queue import Queue

logger = logging.getLogger(__name__)


class Speaker:
    """Non-blocking text-to-speech using macOS `say` or cross-platform fallback."""

    def __init__(
        self,
        speak_letters: bool = True,
        speak_words: bool = True,
        voice: str | None = None,
        rate: int = 200,
    ):
        """Initialize the speaker.

        Args:
            speak_letters: Whether to announce each confirmed letter.
            speak_words: Whether to speak completed words.
            voice: macOS voice name (e.g., "Samantha", "Alex"). None = default.
            rate: Speech rate in words per minute.
        """
        self.speak_letters = speak_letters
        self.speak_words = speak_words
        self.voice = voice
        self.rate = rate
        self._is_macos = platform.system() == "Darwin"

        # Background speech queue
        self._queue: Queue[tuple[str, str]] = Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

        if not self._is_macos:
            logger.warning("TTS: Not on macOS. Speech output disabled.")

    def say_letter(self, letter: str):
        """Announce a confirmed letter."""
        if self.speak_letters and self._is_macos:
            # Use NATO phonetic alphabet for clarity on ambiguous letters
            phonetic = _NATO_ALPHABET.get(letter, letter)
            self._queue.put(("letter", phonetic))

    def say_word(self, word: str):
        """Speak a completed word."""
        if self.speak_words and self._is_macos:
            self._queue.put(("word", word))

    def say_text(self, text: str):
        """Speak arbitrary text."""
        if self._is_macos:
            self._queue.put(("text", text))

    def _worker(self):
        """Background thread that processes the speech queue."""
        while True:
            msg_type, text = self._queue.get()

            try:
                cmd = ["say"]
                if self.voice:
                    cmd.extend(["-v", self.voice])
                cmd.extend(["-r", str(self.rate)])

                if msg_type == "letter":
                    # Speak letters quickly
                    cmd.extend(["-r", str(self.rate + 50)])

                cmd.append(text)
                subprocess.run(cmd, capture_output=True, timeout=5)
            except subprocess.TimeoutExpired:
                pass
            except Exception as e:
                logger.debug(f"TTS error: {e}")
            finally:
                self._queue.task_done()

    def flush(self):
        """Wait for all queued speech to finish."""
        self._queue.join()


# NATO phonetic alphabet — much clearer than raw letters through speakers
_NATO_ALPHABET = {
    "A": "alpha", "B": "bravo", "C": "charlie", "D": "delta",
    "E": "echo", "F": "foxtrot", "G": "golf", "H": "hotel",
    "I": "india", "J": "juliet", "K": "kilo", "L": "lima",
    "M": "mike", "N": "november", "O": "oscar", "P": "papa",
    "Q": "quebec", "R": "romeo", "S": "sierra", "T": "tango",
    "U": "uniform", "V": "victor", "W": "whiskey", "X": "x-ray",
    "Y": "yankee", "Z": "zulu",
}
