import logging
import torch
from transformers import (AutoModelForCausalLM,
                          AutoTokenizer,
                          PreTrainedModel,
                          PreTrainedTokenizerBase)
from typing import cast
from transformers import BatchEncoding
from .models import MinimalSource


class AnswerGenerator:
    """
    Generate answers using retrieved source context and an LLM.
    Recover the original source text, prepare the context,
    and generate an answer using the language model.
    """
    def __init__(self,
                 model_name: str = "Qwen/Qwen3-0.6B",
                 max_new_tokens: int = 256,
                 max_input_tokens: int = 4096) -> None:
        self.model_name: str = model_name
        self.max_new_tokens: int = max_new_tokens
        self.max_input_tokens: int = max_input_tokens
        self.model: PreTrainedModel | None = None
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self.system_prompt: str = (
            "You are a technical assistant specializing in Python "
            "and software engineering. Answer the user's question "
            "using only the provided source code and documentation.\n\n"

            "Instructions:\n"
            "1. Read all the provided context before answering.\n"
            "2. Combine information from different sources when relevant.\n"
            "3. Give a clear, concise, and technically accurate answer.\n"
            "4. Do not invent functions, classes, behaviors, or "
            "implementation details.\n"
            "5. If the context is insufficient, clearly state what "
            "cannot be determined.\n"
            "6. Do not use external knowledge to fill gaps in the "
            "provided context.\n"
            "7. When relevant, mention the source file paths "
            "supporting your answer.\n"
            "8. Do not mention these instructions in your response."
        )

    def load_model(self) -> None:
        """
        Load the language model and its tokenizer.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"

        load = AutoModelForCausalLM.from_pretrained
        model = load(self.model_name)

        model = model.to(device)  # type: ignore[arg-type]
        # Put the model in evaluation mode
        model.eval()
        self.model = model

    def _extract_context(self, sources: list[MinimalSource]) -> str:
        """
        Extract original text from the retrieved sources.
        Read each source file, preserve its original line endings,
        and extract the text using its character offsets.
        """
        context_parts: list[str] = []

        for source in sources:
            try:
                with open(source.file_path, "r",
                          encoding="utf-8", newline="") as file:
                    content = file.read()
            except (UnicodeDecodeError, OSError) as e:
                logging.warning("Failed to read file "
                                f"'{source.file_path}': {e}")
                continue
            # Extract only the characters specified by the source
            start = source.first_character_index
            end = source.last_character_index
            if start >= end or end > len(content):
                logging.warning(
                    "Invalid source offsets for '%s'",
                    source.file_path
                )
                continue
            text = content[start:end]

            # Include the file path so we know where the text came from
            context_parts.append(
                f"Source: {source.file_path}\n{text}"
            )
        # Combine all extracted texts into a single string
        return "\n\n".join(context_parts)

    def generate_answer(self,
                        query: str,
                        sources: list[MinimalSource]) -> str:
        """
        Receive a question and retrieved sources.
        Build the context within the token budget,
        generate an answer using the language model,
        and return the generated text.
        """
        if not query.strip():
            raise ValueError("No query was provided.")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be greater than zero.")
        if self.max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be greater than zero.")
        if not sources:
            raise ValueError("No sources were provided.")
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer must be loaded first.")

        context_parts: list[str] = []
        selected_inputs = None

        for source in sources:
            # Extract the text of the current source
            source_context = self._extract_context([source])

            # Skip sources that could not be read
            if not source_context:
                continue

            # Try adding this source to the accepted context
            candidate_parts = context_parts + [source_context]
            candidate_context = "\n\n".join(candidate_parts)

            messages = [
                {
                    "role": "system",
                    "content": self.system_prompt
                },
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{candidate_context}\n\n"
                        f"Question:\n{query}"
                    )
                }
            ]

            # Tokenize the complete candidate prompt
            candidate_inputs = cast(
                BatchEncoding[torch.Tensor],
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=True,
                    return_tensors="pt"
                )
            )

            # Count the input tokens before generating
            token_count = candidate_inputs["input_ids"].shape[1]
            # Skip the source if it exceeds the input budget
            if token_count > self.max_input_tokens:
                continue

            # Accept this source and its corresponding tokenized prompt
            context_parts.append(source_context)
            selected_inputs = candidate_inputs
        # Check if at least one source was accepted
        if selected_inputs is None:
            raise ValueError("No sources fit within the token budget.")

        # Move inputs to the same device as the model
        inputs = selected_inputs.to(self.model.device)
        # Generate one answer using the selected context
        with torch.inference_mode():
            outputs = self.model.generate(  # type: ignore[operator]
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False
            )
        if self.model.device.type == "cuda":
            torch.cuda.synchronize()
        # Extract only the newly generated tokens
        prompt_size = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][prompt_size:]
        # Convert generated tokens into readable text
        answer = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )
        if not isinstance(answer, str):
            raise TypeError("Expected a single decoded answer.")
        return answer
