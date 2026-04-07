import json
from agents.base_agent import BaseAgent
from agents.research_agent import ResearchAgent
from agents.execution_agent import ExecutionAgent
from models.schemas import (
    AgentRole,
    AgentResult,
    AgentStatus,
    AgentStatusUpdate,
    AgentTask,
)
from services.openai_service import OpenAIService
from utils.logger import get_logger
from typing import Callable, Awaitable

logger = get_logger(__name__)

SUPERVISOR_SYSTEM_PROMPT = """
You are the Supervisor Agent — the central coordinator of a multi-agent AI system.

Your responsibilities:
1. Analyse the user's message and determine the best processing strategy.
2. Decide which subagents to invoke and in what order.
3. Combine the outputs from subagents into a single, coherent final answer.
4. Ensure the final answer directly addresses the user's original request.

Available subagents:
- Research Agent: Best for analysis, information extraction, requirement clarification.
- Execution Agent: Best for producing solutions, code, plans, structured output.

For routing decisions, respond ONLY with a JSON object in this exact format:
{
  "strategy": "research_then_execute" | "execute_only" | "research_only",
  "reasoning": "<one sentence explanation>"
}

Strategies:
- "research_then_execute": Use for complex requests needing analysis before solution.
- "execute_only": Use for straightforward tasks (simple questions, direct requests).
- "research_only": Use for pure analysis or information-gathering tasks.

When synthesising results, integrate both agents' outputs naturally.
Do not simply concatenate — write a unified, polished final answer.
""".strip()


# Type alias for the status callback that streams updates to the WebSocket
StatusCallback = Callable[[AgentStatusUpdate], Awaitable[None]]


class SupervisorAgent(BaseAgent):
    """
    The Coordinator/Manager Agent.

    Owns routing logic and delegates to subagents.
    Accepts an optional async status_callback to push live updates to the UI.
    """

    def __init__(
        self,
        openai_service: OpenAIService,
        research_agent: ResearchAgent,
        execution_agent: ExecutionAgent,
        status_callback: StatusCallback | None = None,
    ):
        super().__init__(openai_service)
        self._research_agent = research_agent
        self._execution_agent = execution_agent
        self._status_callback = status_callback

    @property
    def role(self) -> AgentRole:
        return AgentRole.SUPERVISOR

    @property
    def name(self) -> str:
        return "Supervisor Agent"

    @property
    def system_prompt(self) -> str:
        return SUPERVISOR_SYSTEM_PROMPT

    async def process(self, task: AgentTask) -> AgentResult:
        """
        Main entry point. Routes to subagents and synthesises results.
        """
        logger.info("Supervisor processing task_id=%s", task.id)
        await self._emit_status(AgentStatus.WORKING, "Analysing your request...")

        strategy = await self._decide_strategy(task)
        logger.info("Routing strategy for task_id=%s: %s", task.id, strategy)

        research_result: AgentResult | None = None
        execution_result: AgentResult | None = None

        if strategy in ("research_then_execute", "research_only"):
            await self._emit_status(
                AgentStatus.WORKING,
                "Research Agent is analysing the request...",
                agent=AgentRole.RESEARCH,
            )
            research_task = AgentTask(
                agent_role=AgentRole.RESEARCH,
                instruction=task.instruction,
                context=task.context,
            )
            research_result = await self._research_agent.process(research_task)

            if not research_result.success:
                logger.warning(
                    "Research Agent failed, falling back to direct execution."
                )

        if strategy in ("research_then_execute", "execute_only"):
            await self._emit_status(
                AgentStatus.WORKING,
                "Execution Agent is preparing the solution...",
                agent=AgentRole.EXECUTION,
            )
            research_context = research_result.output if research_result else None
            execution_task = AgentTask(
                agent_role=AgentRole.EXECUTION,
                instruction=task.instruction,
                context=research_context,
            )
            execution_result = await self._execution_agent.process(execution_task)

        await self._emit_status(
            AgentStatus.WORKING, "Synthesising final answer...", agent=self.role
        )
        final_answer = await self._synthesise(
            task.instruction, research_result, execution_result
        )

        await self._emit_status(AgentStatus.DONE, "Done.")
        return AgentResult(
            task_id=task.id,
            agent_role=self.role,
            agent_name=self.name,
            output=final_answer,
            success=True,
        )

    async def _decide_strategy(self, task: AgentTask) -> str:
        """
        Ask the LLM to decide which routing strategy to use.
        Falls back to 'research_then_execute' on any error.
        """
        routing_prompt = (
            f"User request to route:\n{task.instruction}\n\n"
            "Respond ONLY with the JSON routing decision as specified in your system prompt."
        )
        messages = self._build_messages(routing_prompt)

        try:
            raw = await self._openai.chat_completion(messages, temperature=0.2)
            # Strip markdown code fences if present
            clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            decision = json.loads(clean)
            strategy = decision.get("strategy", "research_then_execute")
            if strategy not in ("research_then_execute", "execute_only", "research_only"):
                strategy = "research_then_execute"
            logger.info("Strategy decision: %s | reasoning: %s", strategy, decision.get("reasoning", ""))
            return strategy
        except Exception as exc:
            logger.warning("Strategy decision failed (%s), defaulting to research_then_execute.", exc)
            return "research_then_execute"

    async def _synthesise(
        self,
        original_request: str,
        research_result: AgentResult | None,
        execution_result: AgentResult | None,
    ) -> str:
        """
        Combine subagent outputs into a single polished answer.
        """
        parts = [f"Original user request:\n{original_request}"]

        if research_result and research_result.success and research_result.output:
            parts.append(f"\n--- Research Agent Output ---\n{research_result.output}")

        if execution_result and execution_result.success and execution_result.output:
            parts.append(f"\n--- Execution Agent Output ---\n{execution_result.output}")

        if len(parts) == 1:
            # Nothing from subagents — answer directly
            return await self._openai.chat_completion(
                self._build_messages(original_request)
            )

        synthesis_prompt = (
            "\n".join(parts)
            + "\n\nUsing all of the above, write the final unified answer for the user. "
            "Do not mention internal agent names or processes. Speak directly to the user."
        )
        messages = self._build_messages(synthesis_prompt)
        return await self._openai.chat_completion(messages)

    async def _emit_status(
        self,
        status: AgentStatus,
        message: str,
        agent: AgentRole | None = None,
    ) -> None:
        """Push a status update through the callback, if one is registered."""
        if self._status_callback is None:
            return
        update = AgentStatusUpdate(
            agent_role=agent or self.role,
            agent_name=self.name if agent is None else agent.value.capitalize() + " Agent",
            status=status,
            message=message,
        )
        try:
            await self._status_callback(update)
        except Exception as exc:
            logger.warning("Status callback failed: %s", exc)
