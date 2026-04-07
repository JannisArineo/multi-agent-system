from openai import AsyncOpenAI
from typing import AsyncGenerator
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class OpenAIService:
    """
    Encapsulates all interactions with the OpenAI API.
    Replace or extend this class to swap in different LLM providers.
    """

    def __init__(self):
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model
        self.temperature = settings.openai_temperature
        self.max_tokens = settings.openai_max_tokens

    async def chat_completion(
        self,
        messages: list[dict],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        Send a chat completion request and return the full response text.
        """
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens,
            )
            content = response.choices[0].message.content or ""
            logger.debug(
                "OpenAI response received | tokens_used=%d",
                response.usage.total_tokens if response.usage else 0,
            )
            return content.strip()
        except Exception as exc:
            logger.error("OpenAI API call failed: %s", exc)
            raise

    async def chat_completion_stream(
        self,
        messages: list[dict],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Stream a chat completion response chunk by chunk.
        """
        try:
            stream = await self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as exc:
            logger.error("OpenAI streaming call failed: %s", exc)
            raise
