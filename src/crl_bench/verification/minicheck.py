"""MiniCheck-Flan-T5-Large as a ``Verifier`` (the ``verify`` extra).

torch and transformers are imported only inside ``MiniCheckT5.__init__`` and ``score``, so the
rest of the package (and the CLI) imports without them. The weights are downloaded at the pinned
revision and their sha256 is checked before anything is loaded; they are a pickle file, so
loading needs torch >= 2.6 (``weights_only``).

Reference inference (``minicheck_web/inference.py`` at the pinned revision): the input is
``"predict: " + chunk + eos + claim`` truncated to ``max_input_length`` tokens; one decoder step
from start id 0; the support probability is ``softmax(logits[[3, 209]])[1]``; a premise is cut
into chunks (``chunking.minicheck_chunks``) and scored as the max over them.
"""

from __future__ import annotations

import importlib.metadata as metadata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from crl_bench.retrieval.dense import (
    DenseUnavailableError,
    WeightsError,
    fetch_verified,
    require_weights_only_torch,
    resolve_device,
)
from crl_bench.schemas import VerifierConfig
from crl_bench.verification.base import (
    PairScore,
    verifier_config_sha256,
    verifier_version,
)
from crl_bench.verification.chunking import minicheck_chunks

SUPPORT_TOKEN_IDS: Final = (3, 209)  # (not supported, supported) in the decoder's vocabulary
PREFIX: Final = "predict: "
_FILES: Final = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
)


class TokenizerError(RuntimeError):
    """The fast tokenizer did not load (the slow one needs sentencepiece, not a dependency)."""


def _require_extra() -> None:
    for pkg in ("torch", "transformers"):
        try:
            metadata.version(pkg)
        except metadata.PackageNotFoundError:
            raise DenseUnavailableError("verify") from None


class MiniCheckT5:
    name = "minicheck-flan-t5-large"

    def __init__(self, cfg: VerifierConfig, device: str | None = None) -> None:
        _require_extra()
        require_weights_only_torch()
        root = fetch_verified(
            cfg.model, cfg.revision, cfg.weights_sha256, cfg.weights_file,
            (cfg.weights_file, *_FILES), extra="verify",
        )  # fmt: skip
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.cfg = cfg
        self.version = verifier_version(cfg)
        self.config_sha256 = verifier_config_sha256(cfg)
        self.chunk_words = cfg.chunk_words
        self.device = resolve_device(device or cfg.device)
        # model_max_length is the input limit we apply ourselves (2048), not the 512 the
        # tokenizer config carries: this silences its length warning on the untruncated pass.
        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            str(root), use_fast=True, model_max_length=cfg.max_input_length
        )
        if not getattr(self._tokenizer, "is_fast", False):
            raise TokenizerError(
                "the fast tokenizer did not load; stop and report (no sentencepiece)"
            )
        # tie_word_embeddings=False is what the checkpoint needs (shared and lm_head differ);
        # transformers already refused to tie them and warned, so scores are unchanged.
        model: Any = AutoModelForSeq2SeqLM.from_pretrained(
            str(root), dtype=torch.float32, weights_only=True, tie_word_embeddings=False
        )
        self._model: Any = model.to(self.device).eval()
        self.snapshot: Path = root

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[PairScore]:
        import torch

        tok, eos = self._tokenizer, self._tokenizer.eos_token
        flat: list[tuple[int, str]] = []  # (pair index, input text) per chunk
        n_chunks = [0] * len(pairs)
        for i, (premise, claim) in enumerate(pairs):
            chunks = minicheck_chunks(premise, self.cfg.chunk_words)
            n_chunks[i] = len(chunks)
            flat += [(i, f"{PREFIX}{chunk}{eos}{claim}") for chunk in chunks]
        order = sorted(range(len(flat)), key=lambda j: len(flat[j][1]))  # less padding
        probs = [0.0] * len(flat)
        cut = [False] * len(flat)
        for lo in range(0, len(order), self.cfg.batch):
            idx = order[lo : lo + self.cfg.batch]
            texts = [flat[j][1] for j in idx]
            ids = tok(texts, truncation=False, padding=False)["input_ids"]  # tokenized once
            lengths = [len(x) for x in ids]
            limit = self.cfg.max_input_length
            # what truncation=True does to a single sequence: keep the first limit-1 tokens
            # and the closing </s>
            ids = [x if len(x) <= limit else [*x[: limit - 1], x[-1]] for x in ids]
            enc = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            start = torch.zeros((len(idx), 1), dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = self._model(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                    decoder_input_ids=start,
                ).logits.squeeze(1)  # fmt: skip
            two = logits[:, torch.tensor(SUPPORT_TOKEN_IDS)].float().cpu()
            p = torch.nn.functional.softmax(two, dim=-1)[:, 1].tolist()
            for j, prob, n in zip(idx, p, lengths, strict=True):
                probs[j] = float(prob)
                cut[j] = n > self.cfg.max_input_length
        out: list[PairScore] = []
        at = 0
        for i in range(len(pairs)):
            sl = slice(at, at + n_chunks[i])
            at += n_chunks[i]
            out.append(PairScore(max(probs[sl]), any(cut[sl]), n_chunks[i]))
        return out


__all__ = ["MiniCheckT5", "TokenizerError", "WeightsError"]
