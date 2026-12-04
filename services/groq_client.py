import os
import time
import logging
from groq import Groq, GroqError

logger = logging.getLogger(__name__)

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

    def generate_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
        """
        Calls the Groq API enforcing JSON mode, with automatic retries on failure.
        """
        attempt = 0
        backoff = 1.0  # Initial backoff in seconds

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        while attempt < self.max_retries:
            try:
                response = self.client.chat.completions.create(
                    messages=messages,
                    model=self.model,
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                    max_tokens=max_tokens
                )
                return response.choices[0].message.content

            except GroqError as e:
                attempt += 1
                if attempt >= self.max_retries:
                    logger.error(f"Groq API JSON generation failed after {self.max_retries} attempts: {str(e)}")
                    raise e
                time.sleep(backoff)
                backoff *= 2
                
        return "{}"

    def generate_text(self, system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
        """
        Calls the Groq API for standard plain text generation, with automatic retries on failure.
        """
        attempt = 0
        backoff = 1.0  # Initial backoff in seconds

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        while attempt < self.max_retries:
            try:
                response = self.client.chat.completions.create(
                    messages=messages,
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=max_tokens
                    # Notice we omit response_format={"type": "json_object"} here
                )
                return response.choices[0].message.content

            except GroqError as e:
                attempt += 1
                if attempt >= self.max_retries:
                    logger.error(f"Groq API text generation failed after {self.max_retries} attempts: {str(e)}")
                    raise e
                time.sleep(backoff)
                backoff *= 2
                
        return ""