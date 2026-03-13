"""Tests for action dispatcher."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.actions.dispatcher import ActionDispatcher


@pytest.fixture
def dispatcher():
    """Create a dispatcher with a mock handler for testing."""
    d = ActionDispatcher(log_actions=False)
    # Register a test action that just records calls
    d._test_calls = []
    d.register_action("test_action", lambda: d._test_calls.append("called"))
    return d


class TestDispatch:
    """Test action dispatching."""

    def test_known_action(self, dispatcher):
        result = dispatcher.dispatch("test_action")
        assert result is True
        assert len(dispatcher._test_calls) == 1

    def test_unknown_action(self, dispatcher):
        result = dispatcher.dispatch("nonexistent_action")
        assert result is False

    def test_action_count(self, dispatcher):
        assert dispatcher.action_count == 0
        dispatcher.dispatch("test_action")
        assert dispatcher.action_count == 1
        dispatcher.dispatch("test_action")
        assert dispatcher.action_count == 2


class TestCustomActions:
    """Test custom action registration."""

    def test_register_and_dispatch(self, dispatcher):
        calls = []
        dispatcher.register_action("custom", lambda: calls.append(1))
        dispatcher.dispatch("custom")
        assert calls == [1]

    def test_available_actions(self, dispatcher):
        actions = dispatcher.available_actions
        assert "test_action" in actions
        assert "scroll_up" in actions
        assert "play_pause" in actions


class TestBuiltInActions:
    """Test that built-in actions are registered."""

    def test_all_default_actions_registered(self):
        d = ActionDispatcher(log_actions=False)
        expected = [
            "scroll_up",
            "scroll_down",
            "play_pause",
            "mute_toggle",
            "volume_up",
            "volume_down",
            "next_slide",
            "prev_slide",
            "click",
        ]
        available = d.available_actions
        for action in expected:
            assert action in available, f"Missing built-in action: {action}"
