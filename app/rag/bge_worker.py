"""Isolated CPU encoder. Communicates only through newline-delimited JSON on pipes."""
import json
import os
from pathlib import Path
import socket
import sys
import warnings

INSTRUCTION = "Represent this sentence for searching relevant passages: "
DIMENSIONS = 384
MAX_TOKENS = 512
MAX_BATCH = 16


def offline():
    def blocked(*args, **kwargs):
        raise RuntimeError("Network access is disabled in the embedding worker.")

    socket.create_connection = socket.getaddrinfo = blocked
    socket.socket.connect = socket.socket.connect_ex = socket.socket.sendto = socket.socket.sendmsg = blocked
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")


class Encoder:
    def __init__(self, directory, threads):
        offline()
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                                        use_fast=True)
        self.model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, attn_implementation="eager").eval().cpu()
        if (self.model.config.model_type != "bert" or self.model.config.hidden_size != DIMENSIONS
                or self.model.config.max_position_embeddings != MAX_TOKENS or not self.tokenizer.is_fast):
            raise ValueError("Unexpected pinned encoder configuration.")

    def encode(self, texts, query):
        if (type(query) is not bool or not isinstance(texts, list) or not 1 <= len(texts) <= MAX_BATCH
                or any(not isinstance(text, str) or not text.strip() or len(text) > 16_000 for text in texts)):
            raise ValueError("Invalid embedding batch.")
        texts = [INSTRUCTION + text for text in texts] if query else texts
        tokens = self.tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        truncated = [len(row) > MAX_TOKENS for row in tokens]
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
        with self.torch.inference_mode():
            cls = self.model(**inputs).last_hidden_state[:, 0]
            vectors = self.torch.nn.functional.normalize(cls, p=2, dim=1)
        return {"vectors": vectors.tolist(), "truncated": truncated,
                "token_counts": [len(row) for row in tokens]}


def main():
    encoder = Encoder(Path(sys.argv[1]), int(sys.argv[2]))
    print(json.dumps({"ready": True, "torch": encoder.torch.__version__}), flush=True)
    for line in sys.stdin.buffer:
        try:
            if len(line) > 1_100_000:
                raise ValueError("Embedding batch exceeds protocol limit.")
            payload = json.loads(line)
            answer = encoder.encode(payload["texts"], payload["query"])
        except (ValueError, KeyError, TypeError, RuntimeError) as error:
            answer = {"error": type(error).__name__}
        print(json.dumps(answer, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="The local_dir_use_symlinks parameter is deprecated.*")
    main()
