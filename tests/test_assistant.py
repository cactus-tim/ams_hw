import pytest
from unittest.mock import MagicMock, patch
from assistant import SmartAssistant
from models import RequestType, Classification
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import AIMessage

@pytest.fixture
def assistant():
    with patch("assistant.set_llm_cache"), patch("assistant.ChatOpenAI"):
        ass = SmartAssistant()
        ass.mock_invoke = MagicMock()
        ass.llm = RunnableLambda(ass.mock_invoke)
        return ass

def test_greeting(assistant):
    with patch("assistant.classify_query") as m:
        m.return_value = Classification(request_type=RequestType.SMALL_TALK, confidence=0.9, reasoning="ok")
        res = MagicMock(spec=AIMessage); res.content = "Hi"; res.usage_metadata = {"total_tokens": 5}
        assistant.mock_invoke.return_value = res
        resp = assistant.process("Hi")
        assert resp.request_type == RequestType.SMALL_TALK

def test_question(assistant):
    with patch("assistant.classify_query") as m:
        m.return_value = Classification(request_type=RequestType.QUESTION, confidence=0.9, reasoning="ok")
        res = MagicMock(spec=AIMessage); res.content = "Py"; res.usage_metadata = {"total_tokens": 5}
        assistant.mock_invoke.return_value = res
        resp = assistant.process("What is Python?")
        assert resp.request_type == RequestType.QUESTION

def test_history(assistant):
    res = MagicMock(spec=AIMessage); res.content = "Ok"; res.usage_metadata = {"total_tokens": 5}
    assistant.mock_invoke.return_value = res
    with patch("assistant.classify_query") as m:
        m.return_value = Classification(request_type=RequestType.TASK, confidence=1.0, reasoning="ok")
        assistant.process("Q1"); assistant.process("Q2")
        assert len(assistant.memory.get_history()) == 4

def test_character(assistant):
    assistant.set_character("pirate")
    assert assistant.character == "pirate"

def test_truncation():
    with patch("assistant.ChatOpenAI"), patch("assistant.set_llm_cache"):
        ass = SmartAssistant(); ass.memory.max_messages = 2
        ass.mock_invoke = MagicMock(); ass.llm = RunnableLambda(ass.mock_invoke)
        res = MagicMock(spec=AIMessage); res.content = "R"; res.usage_metadata = {"total_tokens": 1}
        ass.mock_invoke.return_value = res
        with patch("assistant.classify_query") as m:
            m.return_value = Classification(request_type=RequestType.SMALL_TALK, confidence=1.0, reasoning="ok")
            ass.process("1"); ass.process("2")
            assert len(ass.memory.get_history()) == 2

def test_integration(assistant):
    with patch("assistant.classify_query") as m:
        m.return_value = Classification(request_type=RequestType.SMALL_TALK, confidence=1.0, reasoning="ok")
        res = MagicMock(spec=AIMessage); res.content = "I am Ivan"; res.usage_metadata = {"total_tokens": 5}
        assistant.mock_invoke.return_value = res
        assistant.process("My name is Ivan")
        res.content = "Ivan"; assistant.mock_invoke.return_value = res
        assert "Ivan" in assistant.process("Who am I?").content
