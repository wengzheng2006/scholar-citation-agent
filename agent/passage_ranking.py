"""Optional local OpenScholar ranking for a bounded set of citation passages."""

import os
from pathlib import Path


SHORTLIST = 20
NEAR_RADIUS = 2
REMOTE_SLOTS = 3
CHECKPOINT_FILES = ("config.json", "model.safetensors", "sentencepiece.bpe.model")


def ranking_settings(settings, directory):
    if not isinstance(settings, dict) or settings.keys() - {"model_dir", "device"}:
        raise ValueError("passage_reranking 仅支持 model_dir 和 device。")
    path = settings.get("model_dir")
    device = settings.get("device", "auto")
    if not isinstance(path, str) or not path.strip() or device not in ("auto", "cpu", "cuda"):
        raise ValueError("passage_reranking 需要本地 model_dir，device 可为 auto、cpu 或 cuda。")
    return {"model_dir": str((directory / path).resolve()), "device": device}


def method_query(anchor):
    return (f"Where do the authors of this paper actually use or modify the {anchor} method or a component? "
            "Find the implementation action in this paper.")


def lexical_order(texts, query):
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        return list(range(len(texts)))
    scores = (vectorizer.transform([query]) @ matrix.T).toarray()[0]
    return sorted(range(len(texts)), key=lambda i: (-scores[i], i))


def shortlist(paragraphs, near, query):
    """Use the first 20 lexical results plus the citation neighborhood."""
    if not paragraphs:
        return list(near)
    order = lexical_order([p["text"] for p in paragraphs], query)
    selected = {paragraphs[i]["paragraph_number"]: paragraphs[i] for i in order[:SHORTLIST]}
    for p in near:
        selected.setdefault(p["paragraph_number"], p)
    return list(selected.values())


class OpenScholar:
    """Score query/passage pairs with the official OpenScholar checkpoint."""

    def __init__(self, checkpoint, device="auto"):
        checkpoint = Path(checkpoint).resolve()
        missing = [name for name in CHECKPOINT_FILES if not (checkpoint / name).is_file()]
        if missing:
            raise ValueError(f"OpenScholar 模型目录缺少文件：{', '.join(missing)}。目录为 {checkpoint}")
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("启用 OpenScholar 需要安装 requirements-openscholar.txt 中的依赖。") from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("所选 Python 环境的 PyTorch 无法使用 CUDA。")
        if os.name == "nt" and checkpoint.drive.casefold() == Path.cwd().drive.casefold():
            # SentencePiece's Windows file loader may reject CJK absolute paths.
            checkpoint = Path(os.path.relpath(checkpoint))
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, local_files_only=True, use_safetensors=True,
            dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    def compute_score(self, pairs, batch_size=100):
        scores = []
        batch_size = min(batch_size, 8 if self.device == "cuda" else 4)
        with self.torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                inputs = self.tokenizer(pairs[start:start + batch_size], padding=True, truncation=True,
                                        max_length=512, return_tensors="pt").to(self.device)
                scores.extend(self.model(**inputs).logits.view(-1).float().cpu().tolist())
        return scores

    def rank(self, query, paragraphs):
        scores = self.compute_score([[query, p["text"]] for p in paragraphs])
        return [p for _, p in sorted(zip(scores, paragraphs, strict=True), key=lambda row: -row[0])]
