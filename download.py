"""Fetch pinned model artifacts and validate their bytes before use."""

from hashlib import sha256
from pathlib import Path

import requests

FILES = {
    "model_quantized.onnx": "AFDB6F1A0E45B715D0BB9B11772F032C399BABD23BFC31FED1C170AFC848BDB1",
    "tokenizer.json": "DA0E79933B9ED51798A3AE27893D3C5FA4A201126CEF75586296DF9B4D2C62A0",
    "t5_decoder_model_quantized.onnx": "7F090CBD1281A9C896A070B424CEB18DF45DA6E78D16895A14C72387708DB216",
    "t5_encoder_model_quantized.onnx": "968CE399B8DCDFD4C36833DB51E9F78F327F7272EE9E2777FC2B3C8693208E90",
    "t5_tokenizer.json": "D7AF4599A1914D04AAF44839418757F40CCCA4C78033EDEBA369484978378335",
}


def valid(path, digest):
    return path.exists() and sha256(path.read_bytes()).hexdigest().upper() == digest


def main():
    root = Path(__file__).parent / "models"
    root.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        dest = root / name
        if valid(dest, digest):
            print("Verified", name)
            continue
        repo = "flan-t5-small" if name.startswith("t5_") else "all-MiniLM-L6-v2"
        key = ("onnx/" if name.endswith("onnx") else "") + name.removeprefix("t5_")
        with requests.get(
            f"https://huggingface.co/Xenova/{repo}/resolve/main/{key}",
            stream=True,
            timeout=120,
        ) as res:
            res.raise_for_status()
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as out:
                for chunk in res.iter_content(131072):
                    out.write(chunk)
            if not valid(tmp, digest):
                raise ValueError(f"Unexpected model digest for {name}")
            tmp.replace(dest)
            print("Installed", name)


if __name__ == "__main__":
    main()
