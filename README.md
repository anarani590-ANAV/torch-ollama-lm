# Torch Ollama LM

Fine-tune a small open-weight chat model with PyTorch and LoRA, export it to
GGUF, and run it locally with Ollama. The default base model is
[`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
licensed under Apache-2.0. This repository contains the training and serving
code, not model weights; follow the base model's license and terms when using
or redistributing derived weights.

## Requirements

- Python 3.10+
- PyTorch (CPU works; a CUDA GPU is recommended for fine-tuning)
- Ollama
- llama.cpp for GGUF conversion and quantization

Install Python dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Prepare training data

Training data is JSON Lines: one `prompt` and `response` pair per line. Start
with the included examples in `data/train.jsonl`, then replace or extend them
with data you have permission to use.

```json
{"prompt":"What is a unit test?","response":"A unit test checks a small piece of code in isolation."}
```

## Fine-tune

```bash
python -m src.train \
  --data data/train.jsonl \
  --output-dir artifacts/adapter \
  --epochs 3
```

The script uses low-rank adapters and automatically selects the
available device. Override the base model, batch size, sequence length, and
other training options with `python -m src.train --help`.

Merge the adapter into a standalone Hugging Face model:

```bash
python -m src.merge_adapter \
  --adapter-dir artifacts/adapter \
  --output-dir artifacts/merged
```

## Export and serve with Ollama

Build llama.cpp following its upstream instructions. Then convert and quantize
the merged model (the `llama-quantize` executable must be on `PATH`):

```bash
python -m src.export_gguf \
  --model-dir artifacts/merged \
  --llama-cpp-dir /path/to/llama.cpp \
  --output artifacts/torch-ollama-lm-q4_k_m.gguf
```

Create and run the Ollama model:

```bash
ollama create torch-ollama-lm -f Modelfile
ollama run torch-ollama-lm
```

The `Modelfile` expects the quantized GGUF at the path above. Run an automated
HTTP smoke test against the local Ollama server:

```bash
python scripts/test_ollama.py
```

Set `OLLAMA_HOST` to use a server at a different address, or `OLLAMA_MODEL` to
test a differently named model.

## Development

Run the unit tests (no model download required):

```bash
python -m unittest discover -s tests -v
```

## License

The source code in this repository is MIT-licensed. Base model and fine-tuned
weights are subject to the upstream model license and any applicable dataset
licenses.
