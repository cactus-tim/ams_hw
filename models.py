from enum import Enum
from pydantic import BaseModel, Field

class RequestType(str, Enum):
    """Supported types of user requests."""
    QUESTION = "question"
    TASK = "task"
    SMALL_TALK = "small_talk"
    COMPLAINT = "complaint"
    UNKNOWN = "unknown"

class Classification(BaseModel):
    """Pydantic model for request classification results."""
    request_type: RequestType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str

class AssistantResponse(BaseModel):
    """Structured response from the assistant."""
    content: str
    request_type: RequestType
    confidence: float
    tokens_used: int
