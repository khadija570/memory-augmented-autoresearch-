
import os
import json
import time

from google import genai
from google.genai import types


class LLMClient:
    """
    Shared Gemini client with inference
    latency and token consumption tracking.
    """

    def __init__(
        self,
        model_name="gemini-3.8-flash",
        temperature=0.2,
        timeout_seconds=180
    ):

        self.model_name = model_name
        self.temperature = temperature

        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(
                timeout=int(timeout_seconds * 1000)
            )
        )

        self.call_history = []

    def generate(self, prompt):

        start_time = time.perf_counter()

        record = {
            "model": self.model_name,
            "status": "failed",
            "input_tokens": None,
            "output_tokens": None,
            "thinking_tokens": None,
            "total_tokens": None,
            "inference_seconds": None,
            "error": None
        }

        try:

            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    response_mime_type="application/json"
                )
            )

            usage = response.usage_metadata

            if usage is not None:

                record["input_tokens"] = getattr(
                    usage, "prompt_token_count", None
                )

                record["output_tokens"] = getattr(
                    usage, "candidates_token_count", None
                )

                record["thinking_tokens"] = getattr(
                    usage, "thoughts_token_count", None
                )

                record["total_tokens"] = getattr(
                    usage, "total_token_count", None
                )

            if not response.text:
                raise ValueError("Empty LLM response")

            proposal = json.loads(response.text)

            if not isinstance(proposal, dict):
                raise ValueError(
                    "LLM response must be a JSON object"
                )

            record["status"] = "success"

            return proposal

        except Exception as error:

            record["error"] = (
                f"{type(error).__name__}: {error}"
            )

            raise

        finally:

            record["inference_seconds"] = (
                time.perf_counter() - start_time
            )

            self.call_history.append(record)

    def get_metrics(self):

        records = self.call_history

        metrics = {
            "model": self.model_name,
            "total_calls": len(records),
            "successful_calls": sum(
                r["status"] == "success"
                for r in records
            ),
            "failed_calls": sum(
                r["status"] == "failed"
                for r in records
            ),
            "llm_inference_seconds": sum(
                r["inference_seconds"]
                for r in records
            )
        }

        for field in [
            "input_tokens",
            "output_tokens",
            "thinking_tokens",
            "total_tokens"
        ]:

            known_values = [
                r[field]
                for r in records
                if r[field] is not None
            ]

            metrics[field] = (
                sum(known_values)
                if known_values else None
            )

            metrics[f"{field}_missing_calls"] = (
                len(records) - len(known_values)
            )

        return metrics
