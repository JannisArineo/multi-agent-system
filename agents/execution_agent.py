from agents.base_agent import BaseAgent
from models.schemas import AgentRole, AgentResult, AgentTask
from services.openai_service import OpenAIService
from utils.logger import get_logger

logger = get_logger(__name__)

EXECUTION_SYSTEM_PROMPT = """
You are the Execution Agent in a multi-agent AI system.

Your responsibilities:
1. Take the analysis and findings provided by the Research Agent.
2. Formulate a concrete, actionable response or solution to the user's original request.
3. Structure your output so it is directly useful and ready to be presented to the user.
4. If the task involves code, write clean, complete, working code.
5. If the task involves a plan or steps, write a clear numbered list.
6. If the task involves an explanation, write a clear and well-structured answer.

Output format:
- Use Markdown formatting where it improves readability.
- Be thorough but avoid unnecessary padding or filler text.
- Produce a final, polished answer — not notes or bullet-point fragments.

You receive:
- The original user request
- A research summary from the Research Agent

Use both to produce the best possible final answer.
""".strip()


class ExecutionAgent(BaseAgent):
    def __init__(self, openai_service: OpenAIService):
        super().__init__(openai_service)

    @property
    def role(self) -> AgentRole:
        return AgentRole.EXECUTION

    @property
    def name(self) -> str:
        return "Execution Agent"

    @property
    def system_prompt(self) -> str:
        return EXECUTION_SYSTEM_PROMPT

    async def process(self, task: AgentTask) -> AgentResult:
        logger.info("Execution Agent processing task_id=%s", task.id)

        prompt_parts = [f"Original User Request:\n{task.instruction}"]
        if task.context:
            prompt_parts.append(f"\nResearch Summary:\n{task.context}")

        prompt = "\n".join(prompt_parts)
        messages = self._build_messages(prompt)

        try:
            output = await self._openai.chat_completion(messages)
            self._record_exchange(prompt, output)
            logger.info("Execution Agent completed task_id=%s", task.id)
            return AgentResult(
                task_id=task.id,
                agent_role=self.role,
                agent_name=self.name,
                output=output,
                success=True,
            )
        except Exception as exc:
            logger.error(
                "Execution Agent failed task_id=%s | error=%s", task.id, exc
            )
            return AgentResult(
                task_id=task.id,
                agent_role=self.role,
                agent_name=self.name,
                output="",
                success=False,
                error=str(exc),
            )
