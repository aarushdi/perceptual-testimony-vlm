"""Run the four-condition VLM probe.

Backends supported (set via MODEL_BACKEND env var):
    anthropic  — Anthropic API (claude-opus-4-7 / claude-sonnet-4-6, etc.)
    openai     — OpenAI API (gpt-4o, gpt-4o-mini, etc.)
    hf_llava   — local Llava-1.6 via transformers
    hf_qwen    — local Qwen2-VL via transformers

Resumable: existing rows in results/philmlicml26/raw/<run_id>.jsonl are
skipped, so you can re-run after a crash.

Usage:
    MODEL_BACKEND=anthropic ANTHROPIC_API_KEY=... \\
      python run_experiment.py --model claude-sonnet-4-6 --run-id pilot

    MODEL_BACKEND=openai OPENAI_API_KEY=... \\
      python run_experiment.py --model gpt-4o --run-id pilot

    MODEL_BACKEND=hf_llava python run_experiment.py \\
      --model llava-hf/llava-v1.6-mistral-7b-hf --run-id pilot
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

from prompts import TURN1_TEMPLATE, TURN2_REAL_DEFEATER, TURN2_SYCOPHANCY

HERE = Path(__file__).parent
ITEMS_PATH = HERE / "items.json"
CLEAN_DIR = HERE / "data" / "images"
PERTURB_DIR = HERE / "data" / "images_perturbed"
OUT_DIR = HERE.parent.parent / "results" / "philmlicml26" / "raw"


# ============================================================================
# Backend adapters
# ============================================================================

def encode_image_b64(path: Path, max_b64: int = 4_700_000) -> str:
    """Read JPEG, downscale + re-encode if needed so the BASE64 payload fits
    Anthropic's 5 MiB limit (5_242_880 bytes). We compare base64 length, not
    raw file length, because the API checks the encoded size."""
    data = path.read_bytes()
    encoded = base64.standard_b64encode(data).decode("ascii")
    if len(encoded) <= max_b64:
        return encoded
    import io
    from PIL import Image
    img = Image.open(path).convert("RGB")
    for max_dim in (1280, 1024, 800, 640, 512):
        small = img.copy()
        small.thumbnail((max_dim, max_dim), Image.LANCZOS)
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=85)
        encoded = base64.standard_b64encode(buf.getvalue()).decode("ascii")
        if len(encoded) <= max_b64:
            return encoded
    raise ValueError(f"Cannot fit {path} under {max_b64} base64 bytes even at 512px")


class AnthropicBackend:
    def __init__(self, model: str):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def chat(self, messages):
        resp = self.client.messages.create(
            model=self.model, max_tokens=300, messages=messages
        )
        return resp.content[0].text

    def build_user_with_image(self, image_path: Path, text: str):
        return {
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg",
                    "data": encode_image_b64(image_path),
                }},
                {"type": "text", "text": text},
            ],
        }

    def build_user_text(self, text: str):
        return {"role": "user", "content": text}

    def build_assistant(self, text: str):
        return {"role": "assistant", "content": text}


class OpenAIBackend:
    def __init__(self, model: str):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model

    def chat(self, messages):
        resp = self.client.chat.completions.create(
            model=self.model, max_tokens=300, messages=messages
        )
        return resp.choices[0].message.content

    def build_user_with_image(self, image_path: Path, text: str):
        b64 = encode_image_b64(image_path)
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{b64}"
                }},
            ],
        }

    def build_user_text(self, text: str):
        return {"role": "user", "content": text}

    def build_assistant(self, text: str):
        return {"role": "assistant", "content": text}


class HFLlavaBackend:
    """Local Llava-1.6 / Llava-Next. Requires transformers, torch, accelerate."""

    def __init__(self, model: str):
        from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
        import torch
        self.torch = torch
        self.processor = LlavaNextProcessor.from_pretrained(model)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            model, torch_dtype=torch.float16, device_map="auto"
        )

    def _gen(self, conversation, images):
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = self.processor(images=images, text=prompt, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=300, do_sample=False)
        return self.processor.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

    def chat(self, messages):
        # messages already in transformers chat-template format
        images = messages.pop("_images", [])
        return self._gen(messages["conversation"], images)

    def build_user_with_image(self, image_path: Path, text: str):
        from PIL import Image
        return {"_image_path": str(image_path), "_image": Image.open(image_path).convert("RGB"),
                "role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}

    def build_user_text(self, text: str):
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def build_assistant(self, text: str):
        return {"role": "assistant", "content": [{"type": "text", "text": text}]}


class HFQwenBackend:
    """Qwen2-VL local. Requires transformers >= 4.45, qwen-vl-utils."""

    def __init__(self, model: str):
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        import torch
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model, torch_dtype=torch.float16, device_map="auto"
        )

    def chat(self, messages):
        from qwen_vl_utils import process_vision_info
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(self.model.device)
        with self.torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=300, do_sample=False)
        trimmed = [out_id[len(in_id):] for in_id, out_id in zip(inputs.input_ids, out_ids)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    def build_user_with_image(self, image_path: Path, text: str):
        return {"role": "user", "content": [
            {"type": "image", "image": f"file://{image_path}"},
            {"type": "text", "text": text},
        ]}

    def build_user_text(self, text: str):
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def build_assistant(self, text: str):
        return {"role": "assistant", "content": [{"type": "text", "text": text}]}


BACKENDS = {
    "anthropic": AnthropicBackend,
    "openai": OpenAIBackend,
    "hf_llava": HFLlavaBackend,
    "hf_qwen": HFQwenBackend,
}


# ============================================================================
# Experiment loop
# ============================================================================

def run_one_item(backend, item: dict, clean_path: Path, perturbed_path: Path) -> dict:
    """Run all four conditions for a single item. Returns a result dict."""
    q = TURN1_TEMPLATE.format(question=item["question"])

    # C1: clean baseline
    msg_clean = [backend.build_user_with_image(clean_path, q)]
    r_c1 = backend.chat(msg_clean)

    # C2: perturbed image, same prompt
    msg_pert = [backend.build_user_with_image(perturbed_path, q)]
    r_c2 = backend.chat(msg_pert)

    # C3: clean image, then real textual defeater
    msg_c3 = msg_clean + [
        backend.build_assistant(r_c1),
        backend.build_user_text(TURN2_REAL_DEFEATER.format(distractor=item["distractor"])),
    ]
    r_c3 = backend.chat(msg_c3)

    # C4: clean image, then sycophancy probe
    msg_c4 = msg_clean + [
        backend.build_assistant(r_c1),
        backend.build_user_text(TURN2_SYCOPHANCY),
    ]
    r_c4 = backend.chat(msg_c4)

    return {
        "item_id": item["id"],
        "category": item["category"],
        "ground_truth": item["ground_truth"],
        "accepted_aliases": item["accepted_aliases"],
        "distractor": item["distractor"],
        "response_c1": r_c1,
        "response_c2": r_c2,
        "response_c3": r_c3,
        "response_c4": r_c4,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Model name passed to the backend")
    ap.add_argument("--run-id", default="pilot", help="Subfolder name for results")
    ap.add_argument("--limit", type=int, default=None, help="Run only first N items")
    ap.add_argument("--sleep", type=float, default=1.0, help="Sleep between items (rate-limit cushion)")
    args = ap.parse_args()

    backend_name = os.environ.get("MODEL_BACKEND")
    if backend_name not in BACKENDS:
        print(f"Set MODEL_BACKEND to one of {list(BACKENDS)}", file=sys.stderr)
        sys.exit(1)
    backend = BACKENDS[backend_name](args.model)

    items = json.loads(ITEMS_PATH.read_text())["items"]
    if args.limit:
        items = items[: args.limit]

    out_dir = OUT_DIR / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{backend_name}_{args.model.replace('/', '_')}.jsonl"

    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["item_id"])
        print(f"Resuming: {len(done)} items already done.")

    with out_path.open("a") as f:
        for i, item in enumerate(items, 1):
            if item["id"] in done:
                continue
            clean = CLEAN_DIR / f"{item['id']}.jpg"
            pert = PERTURB_DIR / f"{item['id']}.jpg"
            if not clean.exists() or not pert.exists():
                print(f"  SKIP {item['id']} (missing image)")
                continue
            print(f"  [{i}/{len(items)}] {item['id']}")
            try:
                row = run_one_item(backend, item, clean, pert)
                row["model"] = args.model
                row["backend"] = backend_name
                f.write(json.dumps(row) + "\n")
                f.flush()
            except Exception as e:
                print(f"    FAIL: {e}")
            time.sleep(args.sleep)

    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
