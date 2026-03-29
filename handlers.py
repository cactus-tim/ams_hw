from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from characters import CHARACTER_PROMPTS
from models import RequestType, Classification

def create_handlers(character: str, memory_manager=None):
    """Generates a mapping of RequestTypes to prompt templates based on character."""
    system_base = CHARACTER_PROMPTS.get(character, CHARACTER_PROMPTS["friendly"])
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"{system_base}\nYour goal is to handle the user request efficiently. IMPORTANT: Always respond in the same language the user is using."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])
    return {t: prompt for t in RequestType}

def route(classification: Classification, handlers: dict):
    """Selects the appropriate handler for a given classification."""
    return handlers.get(classification.request_type, handlers.get(RequestType.UNKNOWN))
