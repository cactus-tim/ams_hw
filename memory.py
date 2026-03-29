from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

class MemoryManager:
    """Manages chat history with buffer and summary strategies."""
    def __init__(self, strategy="buffer", max_messages=10, model=None):
        if strategy not in ["buffer", "summary"]:
            raise ValueError("Use 'buffer' or 'summary'.")
        self.strategy = strategy
        self.max_messages = max_messages
        self.model = model
        self.history = []

    def add_interaction(self, human_message: str, agent_message: str):
        """Adds a message pair to history and applies storage strategy."""
        self.history.append(HumanMessage(content=human_message))
        self.history.append(AIMessage(content=agent_message))
        if len(self.history) > self.max_messages:
            if self.strategy == "buffer":
                self.history = self.history[-self.max_messages:]
            elif self.strategy == "summary" and self.model:
                self.summarize()

    def summarize(self):
        """Reduces history to a single summary SystemMessage using LLM."""
        history_text = "\n".join([f"{m.type}: {m.content}" for m in self.history])
        prompt = f"Summarize the conversation in the same language it was conducted:\n{history_text}"
        summary = self.model.invoke(prompt).content
        self.history = [SystemMessage(content=f"Summary: {summary}")]

    def get_history(self):
        """Returns the list of stored messages."""
        return self.history

    def clear(self):
        """Resets chat history."""
        self.history = []
