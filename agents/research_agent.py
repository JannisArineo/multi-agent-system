from agents.base_agent import BaseAgent
from models.schemas import AgentRole, AgentResult, AgentTask
from services.openai_service import OpenAIService
from utils.logger import get_logger

logger = get_logger(__name__)

RESEARCH_SYSTEM_PROMPT = """
You are the Research Agent in a multi-agent AI system.

Your responsibilities:
1. Analyse the user's request in depth to understand intent, scope, and requirements.
2. Extract key facts, constraints, and relevant background information from the provided context.
3. Identify what is known, what is ambiguous, and what is missing.
4. Summarise your findings in a clear, structured format that will help other agents act on them.

Output format:
- Start with a short "## Analysis" section (2-3 sentences).
- Follow with "## Key Findings" as a bullet list.
- End with "## Open Questions" for any ambiguities that remain.

Be concise, factual, and structured. Do NOT write final answers or solutions —
that is the responsibility of the Execution Agent. Your job is research and analysis only.
""".strip()


class ResearchAgent(BaseAgent):
    def __init__(self, openai_service: OpenAIService):
        super().__init__(openai_service)

    @property
    def role(self) -> AgentRole:
        return AgentRole.RESEARCH

    @property
    def name(self) -> str:
        return "Research Agent"

    @property
    def system_prompt(self) -> str:
        return RESEARCH_SYSTEM_PROMPT

    async def process(self, task: AgentTask) -> AgentResult:
        logger.info("Research Agent processing task_id=%s", task.id)

        prompt_parts = [f"User Request:\n{task.instruction}"]
        if task.context:
            prompt_parts.append(f"\nAdditional Context:\n{task.context}")

        prompt = "\n".join(prompt_parts)
        messages = self._build_messages(prompt)

        try:
            output = await self._openai.chat_completion(messages)
            self._record_exchange(prompt, output)
            logger.info("Research Agent completed task_id=%s", task.id)
            return AgentResult(
                task_id=task.id,
                agent_role=self.role,
                agent_name=self.name,
                output=output,
                success=True,
            )
        except Exception as exc:
            logger.error("Research Agent failed task_id=%s | error=%s", task.id, exc)
            return AgentResult(
                task_id=task.id,
                agent_role=self.role,
                agent_name=self.name,
                output="",
                success=False,
                error=str(exc),
            )
