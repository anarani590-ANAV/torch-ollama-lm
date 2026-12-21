"""Convert a merged Hugging Face model to quantized GGUF for Ollama."""

import argparse
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--llama-cpp-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/torch-ollama-lm-q4_k_m.gguf"),
    )
    parser.add_argument("--quantization", default="Q4_K_M")
    args = parser.parse_args()

    converter = args.llama_cpp_dir / "convert_hf_to_gguf.py"
    quantizer = shutil.which("llama-quantize")
    if not converter.is_file():
        raise FileNotFoundError(f"llama.cpp converter not found: {converter}")
    if quantizer is None:
        raise FileNotFoundError("llama-quantize is not on PATH")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"merged model directory not found: {args.model_dir}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    f16_path = args.output.with_name(f"{args.output.stem}-f16.gguf")
    subprocess.run(
        [
            "python",
            str(converter),
            str(args.model_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        check=True,
    )
    subprocess.run(
        [quantizer, str(f16_path), str(args.output), args.quantization],
        check=True,
    )
    f16_path.unlink()
    print(f"Saved {args.quantization} GGUF model to {args.output}")


if __name__ == "__main__":
    main()
