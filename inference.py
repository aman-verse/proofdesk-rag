from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).parent / "models"


@lru_cache
def session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(
        str(ROOT / (name + "_quantized.onnx")),
        options,
        providers=["CPUExecutionProvider"],
    )


@lru_cache
def tokenizer(prefix):
    tok = Tokenizer.from_file(str(ROOT / (prefix + "tokenizer.json")))
    tok.no_padding()
    tok.enable_truncation(max_length=512 if prefix else 256)
    return tok


def embed(texts):
    vectors = []
    net = session("model")
    for start in range(0, len(texts), 16):
        encoded = tokenizer("").encode_batch(texts[start : start + 16])
        ids = np.zeros((len(encoded), max(len(x.ids) for x in encoded)), dtype=np.int64)
        for i, x in enumerate(encoded):
            ids[i, : len(x.ids)] = x.ids
        mask = (ids != 0).astype(np.int64)
        hidden = net.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            },
        )[0]
        pooled = (hidden * mask[:, :, None]).sum(axis=1)
        vectors.append(
            pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
        )
    return np.vstack(vectors)


def generate(question, context):
    tok = tokenizer("t5_")
    ids = np.array(
        [
            tok.encode(
                f"Answer the question by copying the relevant sentence. Question: {question} Context: {context}"
            ).ids
        ],
        dtype=np.int64,
    )
    mask = np.ones_like(ids)
    state = session("t5_encoder_model").run(
        None, {"input_ids": ids, "attention_mask": mask}
    )[0]
    decoder = session("t5_decoder_model")
    output = [0]
    for _ in range(48):
        logits = decoder.run(
            ["logits"],
            {
                "input_ids": np.array([output], dtype=np.int64),
                "encoder_attention_mask": mask,
                "encoder_hidden_states": state,
            },
        )[0]
        token = int(logits[0, -1].argmax())
        if token == 1:
            break
        output.append(token)
    return tok.decode(output[1:]).strip()
