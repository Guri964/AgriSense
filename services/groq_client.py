import os
import time
import logging
from groq import Groq, GroqError, APIConnectionError, APITimeoutError

logger = logging.getLogger(__name__)

# HTTP statuses worth retrying with backoff. Anything else (bad key, unknown
# model, malformed request, ...) is permanent and must fail fast instead of
# being retried three times (approved fix item 3).
_TRANSIENT_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


class GroqClient:
    """
    Client wrapper for interacting with the Groq API.
    Handles configuration, retries, and format enforcement (JSON vs Text).
    """

    def __init__(self, model="openai/gpt-oss-20b", temperature=0.1, max_retries=3):
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            logger.warning("GROQ_API_KEY is missing from environment variables.")
        
        # Initialize Groq client
        self.client = Groq(api_key=self.api_key)
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    @staticmethod
    def _is_transient(error: GroqError) -> bool:
        """Connection/timeout errors and 408/409/429/5xx are transient."""
        if isinstance(error, (APIConnectionError, APITimeoutError)):
            return True
        status = getattr(error, "status_code", None)
        return status in _TRANSIENT_STATUS_CODES

    @staticmethod
    def _is_json_validate_failed(error: GroqError) -> bool:
        """True for Groq's HTTP 400 json_validate_failed (server-side JSON
        validation of the raw generation — common with reasoning models)."""
        body = getattr(error, "body", None)
        if isinstance(body, dict) and body.get("code") == "json_validate_failed":
            return True
        return "json_validate_failed" in str(error)

    def _reasoning_kwargs(self) -> dict:
        """gpt-oss models are Harmony reasoning models. In JSON mode the analysis
        channel must stay out of `content` (reasoning_format=parsed) and the
        reasoning effort is bounded so the JSON answer is not truncated before
        Groq's validator sees it (approved fix item 2)."""
        if "gpt-oss" in self.model:
            return {"reasoning_format": "parsed", "reasoning_effort": "low"}
        return {}

    def _request(self, system_prompt: str, user_prompt: str, max_tokens: int, json_mode: bool) -> str:
        """Single shared request path for JSON and text generation.

        Retry policy:
          * json_validate_failed in JSON mode -> retry ONCE without
            response_format (parsing/validation happens client-side).
          * transient errors (408/409/429/5xx, connection, timeout) ->
            retry up to max_retries with exponential backoff.
          * any other error (auth, bad request, unknown model) -> raise
            immediately, no pointless retries (approved fix item 3).
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        attempt = 0
        backoff = 1.0
        use_json_mode = json_mode

        while True:
            kwargs = {
                "messages": messages,
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": max_tokens,
            }
            kwargs.update(self._reasoning_kwargs())
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            try:
                response = self.client.chat.completions.create(**kwargs)
                return response.choices[0].message.content

            except GroqError as e:
                if use_json_mode and self._is_json_validate_failed(e):
                    logger.warning(
                        "Groq json_validate_failed — retrying once without "
                        "response_format (client-side JSON parsing)."
                    )
                    use_json_mode = False
                    continue

                if not self._is_transient(e):
                    logger.error(f"Groq API permanent failure, not retrying: {str(e)}")
                    raise

                attempt += 1
                if attempt >= self.max_retries:
                    logger.error(
                        f"Groq API request failed after {self.max_retries} transient attempts: {str(e)}"
                    )
                    raise
                time.sleep(backoff)
                backoff *= 2

    def generate_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
        """
        Calls the Groq API enforcing JSON mode, with automatic retries on failure.
        """
        return self._request(system_prompt, user_prompt, max_tokens, json_mode=True)

    def generate_text(self, system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
        """
        Calls the Groq API for standard plain text generation, with automatic retries on failure.
        """
        return self._request(system_prompt, user_prompt, max_tokens, json_mode=False)
