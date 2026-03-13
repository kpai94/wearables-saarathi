"""Word buffer — accumulates confirmed letters into words.

Manages a text buffer that receives individual letters from the
stabilizer and builds them into words, with support for backspace
(delete last letter) and clear operations.
"""


class WordBuffer:
    """Accumulates letters into words and maintains a text history."""

    def __init__(self, max_history: int = 10):
        """Initialize the word buffer.

        Args:
            max_history: Maximum number of completed words to keep.
        """
        self.max_history = max_history
        self._current_word: list[str] = []
        self._completed_words: list[str] = []

    def add_letter(self, letter: str):
        """Add a confirmed letter to the current word.

        Args:
            letter: Single uppercase letter (A-Z).
        """
        self._current_word.append(letter)

    def add_space(self):
        """Mark a word boundary — complete the current word."""
        if self._current_word:
            word = "".join(self._current_word)
            self._completed_words.append(word)
            if len(self._completed_words) > self.max_history:
                self._completed_words.pop(0)
            self._current_word = []

    def backspace(self):
        """Delete the last letter from the current word."""
        if self._current_word:
            self._current_word.pop()

    def clear(self):
        """Clear the current word."""
        self._current_word = []

    def finalize_sentence(self) -> str:
        """Commit the current word and return the full sentence.

        Used when a sentence-end gesture fires. Returns the complete
        text (all completed words + current word) and resets the buffer
        for the next sentence.
        """
        # Commit any in-progress word
        if self._current_word:
            word = "".join(self._current_word)
            self._completed_words.append(word)
            self._current_word = []

        sentence = " ".join(self._completed_words)
        self._completed_words = []
        return sentence

    def clear_all(self):
        """Clear everything — current word and history."""
        self._current_word = []
        self._completed_words = []

    @property
    def current_word(self) -> str:
        """The word currently being spelled."""
        return "".join(self._current_word)

    @property
    def current_letters(self) -> list[str]:
        """List of letters in the current word."""
        return list(self._current_word)

    @property
    def completed_words(self) -> list[str]:
        """List of previously completed words."""
        return list(self._completed_words)

    @property
    def full_text(self) -> str:
        """All completed words plus the current word being spelled."""
        parts = self._completed_words.copy()
        if self._current_word:
            parts.append("".join(self._current_word))
        return " ".join(parts)

    @property
    def display_text(self) -> str:
        """Text for display — completed words + current word with cursor."""
        parts = self._completed_words.copy()
        current = "".join(self._current_word)
        parts.append(current + "_")  # Cursor indicator
        return " ".join(parts)
