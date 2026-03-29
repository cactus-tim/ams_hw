from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache
from langchain_openai import ChatOpenAI
from typing import Generator
from models import Classification, AssistantResponse, RequestType
from classifier import classify_query
from handlers import create_handlers, route
from memory import MemoryManager

class SmartAssistant:
    """Core class integrating classification, memory, and task execution."""
    def __init__(self, character: str = "friendly", memory_strategy: str = "buffer", model_name: str = "gpt-4o-mini") -> None:
        self.character = character
        self.model = ChatOpenAI(model=model_name, temperature=0.75)
        self.llm = self.model.with_fallbacks([ChatOpenAI(model="gpt-3.5-turbo", temperature=0.75)])
        self.memory = MemoryManager(
            memory_strategy,
            model=None if memory_strategy == "buffer" else ChatOpenAI(model=model_name, temperature=0)
        )
        self.handlers = create_handlers(character, self.memory)
        set_llm_cache(InMemoryCache())

    def process(self, user_input: str) -> AssistantResponse:
        """Processes input and returns a structured response."""
        classification = classify_query(user_input)
        chain = route(classification, self.handlers) | self.llm
        ai_message = chain.invoke({"input": user_input, "history": self.memory.get_history()})
        self.memory.add_interaction(user_input, ai_message.content)
        tokens = ai_message.usage_metadata.get('total_tokens', 0) if hasattr(ai_message, 'usage_metadata') else 0
        return AssistantResponse(
            content=ai_message.content,
            request_type=classification.request_type,
            confidence=classification.confidence,
            tokens_used=tokens
        )

    def stream(self, user_input: str) -> Generator[str, None, AssistantResponse]:
        """Streams assistant output chunk by chunk."""
        classification = classify_query(user_input)
        chain = route(classification, self.handlers) | self.llm
        parts = []
        for chunk in chain.stream({"input": user_input, "history": self.memory.get_history()}):
            parts.append(chunk.content)
            yield chunk.content
        full = "".join(parts)
        self.memory.add_interaction(user_input, full)
        return AssistantResponse(
            content=full,
            request_type=classification.request_type,
            confidence=classification.confidence,
            tokens_used=0
        )

    def set_character(self, new_character: str):
        """Updates the assistant's personality handlers."""
        self.character = new_character
        self.handlers = create_handlers(new_character, self.memory)

    def set_memory_strategy(self, strategy: str):
        """Changes the memory strategy and updates the model if needed."""
        self.memory.strategy = strategy
        if strategy == "summary" and not self.memory.model:
            self.memory.model = ChatOpenAI(model=self.model.model_name, temperature=0)
