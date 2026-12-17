import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from config import BATCH_SIZE, EMB_PATH, MAX_LENGTH, TASK_INSTRUCTION


def _last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    # tokenizer 使用左侧 padding 时，最后一个位置就是真实末 token。
    left_padding = bool((attention_mask[:, -1] == 1).all())
    if left_padding:
        return hidden[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]


class Embedder:
    def __init__(self, device: str):
        self.device = device
        dtype = torch.float32 if device.startswith("cpu") else torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(EMB_PATH, padding_side="left")
        self.model = AutoModel.from_pretrained(EMB_PATH, dtype=dtype)
        self.model.to(device)
        self.model.eval()

    def encode(self, texts: list[str], as_query: bool = False, batch_size: int = BATCH_SIZE) -> "torch.Tensor":
        if as_query:
            texts = [f"Instruct: {TASK_INSTRUCTION}\nQuery:{text}" for text in texts]
        outputs: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
                hidden = self.model(**encoded).last_hidden_state
                pooled = _last_token_pool(hidden, encoded["attention_mask"])
                pooled = F.normalize(pooled.float(), p=2, dim=1)
                outputs.append(pooled.cpu())
                if start and start % (batch_size * 40) == 0:
                    print(f"  embedded {start}/{len(texts)}", flush=True)
        if not outputs:
            return torch.empty(0, 1024)
        return torch.cat(outputs, dim=0)
