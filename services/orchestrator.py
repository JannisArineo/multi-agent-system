import uuid
from agents.supervisor_agent import SupervisorAgent, StatusCallback
from agents.research_agent import ResearchAgent
from agents.execution_agent import ExecutionAgent
from models.schemas import (
    AgentTask,
    AgentRole,
    AgentResult,
    AgentStatusUpdate,
    FinalResponse,
)
from services.openai_service import OpenAIService
from utils.logger import get_logger

logger = get_logger(__name__)


class Orchestrator:
    """
    The Orchestrator is the single entry point for processing user requests.

    Responsibilities:
    - Instantiate and wire all agents together.
    - Accept a user message and a session ID.
    - Delegate to the SupervisorAgent.
    - Return a structured FinalResponse.

    The status_callback parameter lets the caller (e.g. a WebSocket handler)
    receive live updates while agents are working.

    To add more agents later:
    1. Create a new subclass of BaseAgent.
    2. Instantiate it here and inject it into the SupervisorAgent (or a new coordinator).
    """

    def __init__(self):
        self._openai = OpenAIService()
        self._research_agent = ResearchAgent(self._openai)
        self._execution_agent = ExecutionAgent(self._openai)
        # Supervisor is constructed without a callback; it gets injected per-request
        self._supervisor = SupervisorAgent(
            openai_service=self._openai,
            research_agent=self._research_agent,
            execution_agent=self._execution_agent,
        )
        logger.info("Orchestrator initialised with %d agents.", 3)

    async def handle_request(
        self,
        user_message: str,
        session_id: str | None = None,
        status_callback: StatusCallback | None = None,
    ) -> FinalResponse:
        """
        Process a user message end-to-end.

        Args:
            user_message:     The raw text from the user.
            session_id:       Optional client session identifier for logging.
            status_callback:  Async callable for streaming status updates to the UI.

        Returns:
            FinalResponse with the combined answer and full agent trace.
        """
        sid = session_id or str(uuid.uuid4())
        logger.info("Handling request | session_id=%s | message_preview='%s...'", sid, user_message[:60])

        # Inject the per-request callback into the supervisor
        self._supervisor._status_callback = status_callback

        root_task = AgentTask(
            agent_role=AgentRole.SUPERVISOR,
            instruction=user_message,
        )

        # Collect sub-results for the trace by monkey-patching temporarily;
        # instead, we gather from the supervisor result directly.
        supervisor_result: AgentResult = await self._supervisor.process(root_task)

        if not supervisor_result.success:
            logger.error("Supervisor failed for session_id=%s", sid)
            return FinalResponse(
                session_id=sid,
                user_message=user_message,
                final_answer="An error occurred while processing your request. Please try again.",
                agent_trace=[supervisor_result],
            )

        logger.info("Request completed | session_id=%s", sid)
        return FinalResponse(
            session_id=sid,
            user_message=user_message,
            final_answer=supervisor_result.output,
            agent_trace=[supervisor_result],
        )
