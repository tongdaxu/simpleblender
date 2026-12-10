"""Unified LLM backend for scene generation. No Blender execution."""
import ast
import base64
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

DEFAULT_MODELS = {"openai": "gpt-6.2-astra", "copilot": "gpt-6-astra", "qwen": "Qwen/Qwen3.5-9B", "vllm": "Qwen/Qwen3.8-27B"}

def extract_python(text: str) -> str:
    """Extract Python from a plain or fenced model response."""
    blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text, re.S | re.I)
    code = (max(blocks, key=len) if blocks else text).strip()
    if not code:
        raise ValueError('LLM returned no code')
    try:
        ast.parse(code)
    except SyntaxError as exc:
        exc.generated_code = code
        raise
    return code


def _generate_copilot(prompt: str, system_prompt: str, model: str = DEFAULT_MODELS["copilot"],
                  reference_image=None, previous_code=None, previous_render=None,
                  feedback=None, timeout: int = 1200, copilot: str = 'copilot', text_only=False, target_image=None) -> str:
    """Return Blender Python code without executing it."""
    executable = shutil.which(copilot)
    if not executable:
        raise FileNotFoundError(f'Copilot CLI not found: {copilot}')
    parts = [system_prompt, 'Target scene:\n' + prompt]
    attachments = []
    if reference_image:
        attachments.append((reference_image, 'Reference image: match geometry, colors, layout and camera.'))
    if target_image:
        attachments.append((target_image, 'Ground-truth edited image: use as the desired result.'))
    if previous_code:
        parts.append('Previous scene implementation:\n' + previous_code)
    if previous_render:
        attachments.append((previous_render, 'Previous render: inspect discrepancies and improve the scene.'))
    if feedback:
        parts.append('Feedback:\n' + feedback)
    parts.append('Return only the requested text format. Do not execute code or modify files.' if text_only else 'Return only a complete executable Blender Python script. Do not execute code or modify files.')
    env = os.environ.copy()
    env.pop('OPENAI_API_KEY', None)
    with tempfile.TemporaryDirectory(prefix='scene-copilot-') as directory:
        workdir = Path(directory)
        command = [executable, '--model', model, '--silent', '--no-ask-user', '--deny-tool=write', '--deny-tool=shell']
        for i, (source, description) in enumerate(attachments, 1):
            source = Path(source).resolve(strict=True)
            target = workdir / f'image_{i}{source.suffix}'
            shutil.copyfile(source, target)
            command.extend(['--attachment', str(target)])
            parts.append(f'Attachment {i} ({target.name}): {description}')
        command.extend(['--prompt', '\n\n'.join(parts)])
        result = subprocess.run(command, cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'Copilot exited with {result.returncode}:\n{result.stderr}\n{result.stdout}')
    return require_text(result.stdout) if text_only else extract_python(result.stdout)



def image_to_content(image_path):
    """Convert a local image to an OpenAI image input."""
    image_path = Path(image_path)

    mime_type = mimetypes.guess_type(str(image_path))[0]

    if mime_type not in {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
    }:
        raise ValueError(f"Unsupported image: {image_path}")

    encoded = base64.b64encode(
        image_path.read_bytes()
    ).decode("utf-8")

    return {
        "type": "input_image",
        "image_url": (
            f"data:{mime_type};base64,{encoded}"
        ),
        "detail": "high",
    }


def _generate_openai(
    client,
    system_prompt,
    model,
    reasoning_effort,
    prompt,
    reference_image=None,
    previous_code=None,
    previous_render=None,
    feedback=None,
    timeout=1200,
    text_only=False,
    target_image=None,
):
    """Generate or refine Blender Python code."""

    content = [
        {
            "type": "input_text",
            "text": f"Target scene:\n{prompt}",
        }
    ]

    if reference_image:
        content.append({
            "type": "input_text",
            "text": "The following is the reference image.",
        })
        content.append(
            image_to_content(reference_image)
        )

    if target_image:
        content.append({"type": "input_text", "text": "Ground-truth edited image: use as the desired result."})
        content.append(image_to_content(target_image))

    if previous_code:
        content.append({
            "type": "input_text",
            "text": (
                "Previous scene implementation:\n"
                + previous_code
            ),
        })

    if previous_render:
        content.append({
            "type": "input_text",
            "text": (
                "The following image is the actual render "
                "produced by the previous implementation. "
                "Compare it with the target description "
                "and reference image."
            ),
        })
        content.append(
            image_to_content(previous_render)
        )

    if feedback:
        content.append({
            "type": "input_text",
            "text": feedback,
        })

    response = client.responses.create(
        model=model,
        reasoning={"effort": reasoning_effort},
        input=[
            {
                "role": "developer",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": content,
            },
        ],
        max_output_tokens=32768,
        timeout=timeout,
    )

    if response.status != "completed":
        raise RuntimeError(
            f"Incomplete response: {response.incomplete_details}"
        )

    return require_text(response.output_text) if text_only else extract_python(response.output_text)



_TORCH_MODELS = {}


def _generate_qwen(prompt, system_prompt, model, reference_image=None,
                         previous_code=None, previous_render=None, feedback=None,
                         timeout=1200, text_only=False, max_tokens=32768,
                         thinking=True, device="cuda:0", target_image=None):
    """Native Transformers inference; cache one model per process/device."""
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, StoppingCriteria, StoppingCriteriaList
    from PIL import Image
    import time
    key = (model, device)
    if key not in _TORCH_MODELS:
        processor = AutoProcessor.from_pretrained(model)
        network = Qwen3_5ForConditionalGeneration.from_pretrained(
            model, dtype=torch.bfloat16, device_map={"": device}).eval()
        _TORCH_MODELS[key] = processor, network
    processor, network = _TORCH_MODELS[key]
    content = []
    def add_text(text):
        content.append({"type": "text", "text": text})
    def add_image(path):
        with Image.open(path) as im:
            content.append({"type": "image", "image": im.convert("RGB")})
    add_text("Target scene:\n" + prompt)
    if reference_image:
        add_text("Reference image: match geometry, colors, layout and camera.")
        add_image(reference_image)
    if target_image:
        add_text("Ground-truth edited image: use as the desired result.")
        add_image(target_image)
    if previous_code:
        add_text("Previous scene implementation:\n" + previous_code)
    if previous_render:
        add_text("Previous render: inspect discrepancies and improve the scene.")
        add_image(previous_render)
    if feedback:
        add_text("Feedback:\n" + feedback)
    add_text("Return only the requested text format." if text_only else
             "Return only a complete executable Blender Python script.")
    messages = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": content}]
    inputs = processor.apply_chat_template(messages, tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors="pt",
        enable_thinking=thinking).to(device)
    deadline = time.monotonic() + timeout
    class Deadline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return time.monotonic() >= deadline
    with torch.inference_mode():
        output = network.generate(**inputs, max_new_tokens=max_tokens,
            do_sample=True, temperature=1.0 if thinking else 0.7,
            top_p=0.95 if thinking else 0.8, top_k=20,
            stopping_criteria=StoppingCriteriaList([Deadline()]))
    if time.monotonic() >= deadline:
        raise TimeoutError("Qwen PyTorch generation exceeded timeout")
    generated = output[0, inputs["input_ids"].shape[1]:]
    text = processor.decode(generated, skip_special_tokens=False)
    if len(generated) >= max_tokens and int(generated[-1]) not in (network.generation_config.eos_token_id if isinstance(network.generation_config.eos_token_id, list) else [network.generation_config.eos_token_id]):
        raise RuntimeError("Qwen reached max_new_tokens before completing the response")
    # Thinking templates may put the opening tag in the input prompt.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        raise RuntimeError("Qwen reasoning did not finish")
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return require_text(text) if text_only else extract_python(text)

def _generate_vllm(client, prompt, system_prompt, model, reference_image=None,
                   previous_code=None, previous_render=None, feedback=None,
                   timeout=1200, text_only=False, max_tokens=32768,
                   thinking=True, reasoning_effort="medium", target_image=None):
    """Multimodal Chat Completions against a shared vLLM server."""
    content = []
    def add_text(text):
        content.append({"type": "text", "text": text})
    def add_image(path):
        from PIL import Image
        from io import BytesIO
        with Image.open(path) as im:
            buf = BytesIO()
            im.convert("RGB").save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    add_text("Target scene:\n" + prompt)
    if reference_image:
        add_text("Reference image: match geometry, colors, layout and camera.")
        add_image(reference_image)
    if target_image:
        add_text("Ground-truth edited image: use as the desired result.")
        add_image(target_image)
    if previous_code:
        add_text("Previous scene implementation:\n" + previous_code)
    if previous_render:
        add_text("Previous render: inspect discrepancies and improve the scene.")
        add_image(previous_render)
    if feedback:
        add_text("Feedback:\n" + feedback)
    add_text("Return only the requested text format." if text_only else
             "Return only a complete executable Blender Python script.")
    template = {"enable_thinking": thinking}
    if thinking:
        template["reasoning_effort"] = ("xhigh" if reasoning_effort in ("high", "max", "xhigh") else reasoning_effort)
    response = client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": system_prompt},
                               {"role": "user", "content": content}],
        max_tokens=max_tokens, timeout=timeout,
        temperature=1.0 if thinking else 0.7,
        top_p=0.95 if thinking else 0.8,
        presence_penalty=0.0 if thinking else 1.5,
        extra_body={"chat_template_kwargs": template, "top_k": 20,
                    "min_p": 0.0, "repetition_penalty": 1.0})
    if not response.choices:
        raise RuntimeError("vLLM returned no choices")
    choice = response.choices[0]
    if choice.finish_reason != "stop":
        raise RuntimeError(f"Incomplete vLLM response: {choice.finish_reason}")
    text = choice.message.content or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        raise RuntimeError("vLLM reasoning did not finish")
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return require_text(text) if text_only else extract_python(text)


def require_text(text):
    text = (text or "").strip()
    if not text:
        raise ValueError("LLM returned an empty scene description")
    return text


class LLMBackend:
    """Reuse a selected provider across scene refinement iterations."""

    def __init__(self, backend="openai", model=None, reasoning_effort="medium",
                 copilot="copilot", timeout=1200, client=None,
                 qwen_max_tokens=32768, qwen_thinking=True, qwen_device="cuda:0",
                 vllm_url=None, vllm_max_tokens=32768, vllm_thinking=True):
        if backend not in DEFAULT_MODELS:
            raise ValueError(f"Unknown LLM backend: {backend}")
        self.backend = backend
        self.model = model or DEFAULT_MODELS[backend]
        self.reasoning_effort = reasoning_effort
        self.copilot = copilot
        self.timeout = timeout
        self.client = client
        self.qwen_max_tokens = qwen_max_tokens
        self.qwen_thinking = qwen_thinking
        self.qwen_device = qwen_device
        self.vllm_max_tokens = vllm_max_tokens
        self.vllm_thinking = vllm_thinking
        if backend == "vllm" and client is None:
            from openai import OpenAI
            self.client = OpenAI(base_url=vllm_url or os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
                                 api_key=os.getenv("VLLM_API_KEY", "EMPTY"), max_retries=0)
        if backend == "openai" and client is None:
            from openai import OpenAI
            self.client = OpenAI()

    def generate_code(self, prompt, system_prompt, reference_image=None,
                      previous_code=None, previous_render=None, feedback=None, *, target_image=None):
        common = dict(prompt=prompt, system_prompt=system_prompt, model=self.model,
                      reference_image=reference_image, previous_code=previous_code,
                      previous_render=previous_render, feedback=feedback, timeout=self.timeout)
        if target_image is not None:
            common["target_image"] = target_image
        if self.backend == "openai":
            return _generate_openai(client=self.client, reasoning_effort=self.reasoning_effort, **common)
        if self.backend == "vllm":
            return _generate_vllm(client=self.client, max_tokens=self.vllm_max_tokens,
                                  thinking=self.vllm_thinking, reasoning_effort=self.reasoning_effort, **common)
        if self.backend == "qwen":
            return _generate_qwen(max_tokens=self.qwen_max_tokens, thinking=self.qwen_thinking, device=self.qwen_device, **common)
        return _generate_copilot(copilot=self.copilot, **common)

    def generate_text(self, prompt, system_prompt, reference_image=None,
                      previous_code=None, previous_render=None, feedback=None):
        """Generate a plain-text scene specification using either provider."""
        common = dict(prompt=prompt, system_prompt=system_prompt, model=self.model,
                      reference_image=reference_image, previous_code=previous_code,
                      previous_render=previous_render, feedback=feedback,
                      timeout=self.timeout, text_only=True)
        if self.backend == "openai":
            return _generate_openai(client=self.client, reasoning_effort=self.reasoning_effort, **common)
        if self.backend == "vllm":
            return _generate_vllm(client=self.client, max_tokens=self.vllm_max_tokens,
                                  thinking=self.vllm_thinking, reasoning_effort=self.reasoning_effort, **common)
        if self.backend == "qwen":
            return _generate_qwen(max_tokens=self.qwen_max_tokens, thinking=self.qwen_thinking, device=self.qwen_device, **common)
        return _generate_copilot(copilot=self.copilot, **common)
