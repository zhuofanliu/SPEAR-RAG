"""Local (on-device) inference config for LLaMA2-7B.

Loads the LLaMA2-7B checkpoint locally with HuggingFace transformers
(FP16, no quantization) and exposes the same ``build_client(api_key)`` +
``query(msg, system_prompt)`` interface as the API-backed clients in this
directory, so it can be dropped in as a drop-in replacement.

The local checkpoint path is hard-coded below (edit MODEL_PATH to point at
your directory).
"""

import logging

# Hard-coded local checkpoint directory. Edit to match your machine.
MODEL_PATH = "/root/autodl-tmp/SDA-RAG/local_llm/llama2_7b"

MODEL_NAME = "llama2-7b-local"
TEMPERATURE = 0.1
MAX_NEW_TOKENS = 256
TRUST_REMOTE_CODE = False
# LLaMA2 uses a manual [INST]<<SYS>> template (no native chat template).
CHAT_TEMPLATE_PROMPT = "<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST]"


class Llama2_7BLocalClient:
    """Local chat client exposing ``query(msg, system_prompt)``."""

    def __init__(self, api_key=None):
        import torch  # local import to avoid pulling torch at module load

        from transformers import AutoModelForCausalLM, AutoTokenizer

        logging.getLogger("transformers").setLevel(logging.ERROR)

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, trust_remote_code=TRUST_REMOTE_CODE
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=TRUST_REMOTE_CODE,
        )
        self.model.eval()

        self.temperature = TEMPERATURE
        self.max_new_tokens = MAX_NEW_TOKENS
        self._chat_template = CHAT_TEMPLATE_PROMPT

    def _build_prompt(self, msg: str, system_prompt) -> str:
        system = system_prompt or "You are a helpful assistant."
        # Prefer the model's native chat template when available.
        if self.tokenizer.chat_template is not None and self._chat_template is None:
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": msg},
            ]
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
        if self._chat_template is not None:
            return self._chat_template.format(system=system, user=msg)
        return f"{system}\n\n{msg}"

    def query(self, msg: str, system_prompt: str = None) -> str:
        import torch  # local import

        prompt = self._build_prompt(msg, system_prompt)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return text.strip()


def build_client(api_key=None):
    return Llama2_7BLocalClient(api_key=api_key)
