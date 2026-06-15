"""
Ollama client wrapper with structured-output discipline.

Strategy for getting reliable JSON out of a 7B model:
  - Send the model an EXAMPLE of a valid response, not the abstract JSON schema
  - 7B models are much better at mimicking examples than interpreting schemas
  - The caller provides the example as a Pydantic instance; we serialize it
  - We still validate the response against the schema before returning
  - On validation failure, we retry once with the error message in the prompt

Why this works: 7B-class models in JSON mode often confuse "produce JSON matching
this schema" with "produce JSON that IS this schema" — they'll echo the schema
back as their answer. Showing them a concrete example instead avoids this
confusion entirely.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Type, TypeVar, Optional

from pydantic import BaseModel, ValidationError
from ollama import chat


T = TypeVar('T', bound=BaseModel)


class LLMCallError(RuntimeError):
    """Raised when the LLM produces invalid output after retry."""
    pass


def call_llm_for_json(
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_schema: Type[T],
    example_response: T,
    log_path: Optional[Path] = None,
    max_retries: int = 1,
) -> tuple[T, int]:
    """
    Call the LLM and parse its response as JSON matching the given schema.

    Args:
      model: Ollama model name (e.g. 'qwen2.5:7b')
      system_prompt: System-level instructions for the model
      user_prompt: The task-specific user message
      response_schema: A Pydantic class; the response must validate against it
      example_response: A concrete instance of response_schema with placeholder
                        values. The model is shown this as an example of the
                        desired output format.
      log_path: If given, append a JSON log entry of this call
      max_retries: Number of retries on validation failure (default 1)

    Returns:
      (parsed_response, n_calls_made)

    Raises:
      LLMCallError if the response fails to validate after max_retries+1 attempts.
    """
    # Serialize the example to JSON. This is what the model will see and mimic.
    example_str = example_response.model_dump_json(indent=2)

    # Get field descriptions from the schema for clarity (without showing raw schema)
    field_descriptions = _format_field_descriptions(response_schema)

    base_user_prompt = (
        f"{user_prompt}\n\n"
        f"Respond with a single JSON object with the same structure as this example:\n\n"
        f"```json\n{example_str}\n```\n\n"
        f"Field descriptions:\n{field_descriptions}\n\n"
        f"Replace the example values with values appropriate to the question above. "
        f"Respond ONLY with the JSON object — no other text before or after."
    )

    last_error: Optional[str] = None
    raw_responses: list[str] = []

    for attempt in range(max_retries + 1):
        if attempt == 0:
            current_user_prompt = base_user_prompt
        else:
            current_user_prompt = (
                f"{base_user_prompt}\n\n"
                f"On your previous attempt, the response failed validation with this error:\n"
                f"{last_error}\n\n"
                f"Please produce a corrected JSON response. Remember: the structure must "
                f"match the example, but the values should answer the question."
            )

        response = chat(
            model=model,
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': current_user_prompt},
            ],
            format='json',
        )
        raw_text = response['message']['content']
        raw_responses.append(raw_text)

        try:
            parsed_json = json.loads(raw_text)
            validated = response_schema.model_validate(parsed_json)
            if log_path is not None:
                _append_log(
                    log_path, model=model,
                    system_prompt=system_prompt,
                    user_prompt=current_user_prompt,
                    raw_responses=raw_responses,
                    success=True, n_attempts=attempt + 1,
                )
            return validated, attempt + 1

        except json.JSONDecodeError as e:
            last_error = f"JSON parse error: {e}. Raw output (first 300 chars): {raw_text[:300]}"
        except ValidationError as e:
            last_error = f"Pydantic validation error: {str(e)[:600]}"
        except Exception as e:
            last_error = f"Unexpected error: {type(e).__name__}: {e}"

    if log_path is not None:
        _append_log(
            log_path, model=model,
            system_prompt=system_prompt,
            user_prompt=current_user_prompt,
            raw_responses=raw_responses,
            success=False, n_attempts=max_retries + 1,
        )
    raise LLMCallError(
        f"LLM failed to produce valid {response_schema.__name__} after "
        f"{max_retries + 1} attempts. Last error: {last_error}"
    )


def _format_field_descriptions(schema_class: Type[BaseModel]) -> str:
    """
    Extract field descriptions from a Pydantic model and format them as
    a bulleted list. This gives the model semantic context for each field
    without the visual noise of full JSON Schema.
    """
    lines = []
    for name, field_info in schema_class.model_fields.items():
        desc = field_info.description or "(no description)"
        # Truncate long descriptions to keep prompt compact
        if len(desc) > 200:
            desc = desc[:200] + "..."
        lines.append(f"  - {name}: {desc}")
    return "\n".join(lines)


def _append_log(
    log_path: Path,
    model: str,
    system_prompt: str,
    user_prompt: str,
    raw_responses: list[str],
    success: bool,
    n_attempts: int,
) -> None:
    """Append a JSON log entry for this LLM call."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now().isoformat(),
        "model": model,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "raw_responses": raw_responses,
        "success": success,
        "n_attempts": n_attempts,
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry, indent=2))
        f.write("\n---\n")
