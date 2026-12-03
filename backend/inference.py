from contextlib import nullcontext
from functools import lru_cache
from threading import Lock

from backend.config import ADAPTER_DIR, MODEL_NAME


_generation_lock = Lock()
REPETITION_PENALTY = 1.05


@lru_cache(maxsize=1)
def load_model(adapter_dir: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    assert torch.cuda.is_available(), "4-bit Qwen inference requires CUDA."
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    assert tokenizer.pad_token_id is not None, "The adapter tokenizer needs a pad token."
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tokenizer


def generate_text(
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    adapter_dir: str = ADAPTER_DIR,
    use_adapter: bool = True,
) -> str:
    import torch

    # PEFT changes shared adapter state; serialize generation across requests.
    with _generation_lock, torch.inference_mode():
        model, tokenizer = load_model(adapter_dir)
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        settings = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": tokenizer.pad_token_id,
            "repetition_penalty": REPETITION_PENALTY,
        }
        if temperature > 0:
            settings.update(temperature=temperature, top_p=top_p)

        with nullcontext() if use_adapter else model.disable_adapter():
            output = model.generate(**inputs, **settings)
        generated = output[0][inputs["input_ids"].shape[-1]:]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()
