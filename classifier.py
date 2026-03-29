import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import PydanticOutputParser
from models import Classification, RequestType

load_dotenv()

SYSTEM_PROMPT = """You are a request classifier. Classify user messages into 5 types:
1. small_talk: Greetings or general chat. Examples: "Hi", "How are you?".
2. question: Fact-seeking. Examples: "What is Python?", "Tell me about Mars".
3. task: Action requests. Examples: "Write code", "Translate this text".
4. complaint: Negative feedback. Examples: "You're wrong", "Too slow".
5. unknown: Gibberish or unclear. Examples: "asdfgh", "!!!".

IMPORTANT: Always classify based on content. You must respond in the same language as the user query.

Few-shot examples:
- "Hello" -> small_talk
- "Who are you?" -> small_talk
- "Capital of France?" -> question
- "How does AI work?" -> question
- "Write a poem" -> task
- "Help me with math" -> task
- "I hate you" -> complaint
- "Your answer is bad" -> complaint
- "qwerty" -> unknown
- "123" -> unknown

Reason step by step.
{format_instructions}"""

def get_classifier_chain():
    """Creates LCEL chain for classification."""
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    parser = PydanticOutputParser(pydantic_object=Classification)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{query}")
    ])
    return (
        {"query": RunnablePassthrough(), "format_instructions": lambda _: parser.get_format_instructions()}
        | prompt
        | model
        | parser
    )

def classify_query(query: str) -> Classification:
    """Invokes the classification chain with fallback handling."""
    chain = get_classifier_chain()
    try:
        return chain.invoke(query)
    except Exception as e:
        return Classification(
            request_type=RequestType.UNKNOWN,
            confidence=0.5,
            reasoning=f"Error: {str(e)}"
        )
