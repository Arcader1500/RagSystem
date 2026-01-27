import os
from openai import OpenAI
from typing import List
import config
from src.core.prompts import RAG_PROMPT_TEMPLATE, SYSTEM_PROMPT

class LLM:
    def __init__(self, api_key: str = None, base_url: str = None, model_name: str = None, temperature: float = config.LLM_TEMPERATURE):
        """
        Initialize the OpenAI-compatible client.
        """
        # Use config defaults if not provided
        self.api_key = api_key or config.LLM_API_KEY or os.getenv("OPENAI_API_KEY") or "dummy"
        self.base_url = base_url or config.LLM_BASE_URL or os.getenv("OPENAI_BASE_URL")
        self.model_name = model_name or config.LLM_MODEL_NAME
        self.temperature = temperature

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

    def construct_prompt(self, query: str, context_chunks: List[str]) -> str:
        """
        Builds the prompt by combining the user query with retrieved context.
        """
        # Join chunks with a clear separator
        context_str = "\n\n---\n\n".join(context_chunks)
        return RAG_PROMPT_TEMPLATE.format(context_str=context_str, query=query)

    def generate_answer(self, query: str, context_chunks: List[str]) -> str:
        """
        Sends the prompt to the LLM and returns the response.
        """
        prompt = self.construct_prompt(query, context_chunks)

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error during inference: {e}"

    def generate_answer_stream(self, query: str, context_chunks: List[str]):
        """
        Yields chunks of the response from the LLM.
        """
        prompt = self.construct_prompt(query, context_chunks)

        try:
            stream = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                stream=True
            )
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            yield f"Error during stream inference: {e}"
