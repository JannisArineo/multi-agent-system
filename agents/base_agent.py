from abc import ABC, abstractmethod
from models.schemas import AgentRole, AgentResult, AgentTask
from services.openai_service import OpenAIService
from utils.logger import get_logger


class BaseAgent(ABC):
    """
    Abstract base class for all agents.

    Every agent has:
    - A unique role identifier (AgentRole)
    - A human-readable name
    - A system prompt that defines its persona and capabilities
    - Access to the shared OpenAIService
    - A process() method that handles an AgentTask

    To add a new agent: subclass BaseAgent, define role/name/system_prompt,
    and implement the process() method.
    """

    def __init__(self, openai_service: OpenAIService):
        self._openai = openai_service
        self._logger = get_logger(f"agent.{self.role.value}")
        self._conversation_history: list[dict] = []

    @property
    @abstractmethod
    def role(self) -> AgentRole:
        """The agent's role identifier."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable agent name shown in the UI."""
        ...

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """System prompt that defines the agent's behaviour."""
        ...

    @abstractmethod
    async def process(self, task: AgentTask) -> AgentResult:
        """Process a task and return a structured result."""
        ...

    def _build_messages(self, user_content: str) -> list[dict]:
        """Build the messages list for an OpenAI call."""
        messages = [{"role": "system", "content": self.system_prompt}]
        messages += self._conversation_history
        messages.append({"role": "user", "content": user_content})
        return messages

    def _record_exchange(self, user_content: str, assistant_content: str) -> None:
        """Persist a turn in the agent's conversation history for multi-turn context."""
        self._conversation_history.append({"role": "user", "content": user_content})
        self._conversation_history.append(
            {"role": "assistant", "content": assistant_content}
        )
        # Keep history bounded to last 10 turns (20 messages)
        if len(self._conversation_history) > 20:
            self._conversation_history = self._conversation_history[-20:]

    def reset_history(self) -> None:
        """Clear conversation history (e.g. between sessions)."""
        self._conversation_history = []

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} role={self.role.value}>"
