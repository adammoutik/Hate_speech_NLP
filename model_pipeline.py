import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import pandas as pd
import torch

MAX_LENGTH = 240
DEFAULT_MODEL_DIR = Path(__file__).parent / "models"


class SocialMediaTextCleaner:
    """
    Specialized preprocessing pipeline for Hate Speech & Toxic Comment detection.
    Handles @mentions, #hashtags, URLs, IP addresses, Wiki markup, word obfuscation,
    and bilingual social media slang normalization.
    """

    SLANG_MAP = {
        # English internet slang & contractions
        "u": "you",
        "ur": "your",
        "r": "are",
        "pls": "please",
        "plz": "please",
        "ppl": "people",
        "idk": "i do not know",
        "imo": "in my opinion",
        "imho": "in my humble opinion",
        "tbh": "to be honest",
        "stfu": "shut the fuck up",
        "gtfo": "get the fuck out",
        "wtf": "what the fuck",
        "wth": "what the hell",
        "af": "as fuck",
        "lmao": "laughing my ass off",
        "omfg": "oh my fucking god",
        "nvm": "nevermind",
        "smh": "shaking my head",
        "kys": "kill yourself",
        # French social media slang
        "slt": "salut",
        "bjr": "bonjour",
        "mdr": "mort de rire",
        "ptdr": "pete de rire",
        "fdp": "fils de pute",
        "ntm": "nique ta mere",
        "tg": "ta gueule",
        "ftg": "ferme ta gueule",
        "tkt": "ne t inquiete pas",
        "jsp": "je ne sais pas",
    }

    OBFUSCATION_PATTERNS = [
        (re.compile(r"\bf[\*\!\@#\$%\^&\.\-_]+c?k\b", re.IGNORECASE), "fuck"),
        (re.compile(r"\bs[\*\!\@#\$%\^&\.\-_]+t\b", re.IGNORECASE), "shit"),
        (re.compile(r"\bb[\*\!\@#\$%\^&\.\-_1]+tch\b", re.IGNORECASE), "bitch"),
        (re.compile(r"\ba[\*\!\@#\$%\^&\$]+h[o0]le\b", re.IGNORECASE), "asshole"),
        (re.compile(r"\bid[1!l][o0]t\b", re.IGNORECASE), "idiot"),
        (re.compile(r"\bst[u\*]+p[1!i]d\b", re.IGNORECASE), "stupid"),
        (re.compile(r"\bc[\*\!\@#\$%\^&]+nt\b", re.IGNORECASE), "cunt"),
    ]

    URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
    MENTION_RE = re.compile(r"@\w+|\[\[User:[^\]]+\]\]|User:\w+", re.IGNORECASE)
    HASHTAG_RE = re.compile(r"#(\w+)")
    IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    WIKI_MARKUP_RE = re.compile(r"={2,}|\[\[|\]\]|\{\{|\}\}|'''|''")
    HTML_RE = re.compile(r"<[^>]+>")
    ELONGATED_CHAR_RE = re.compile(r"([a-zA-Z])\1{2,}")
    MULTI_PUNCT_RE = re.compile(r"([!?.])\1{2,}")
    NON_ALPHANUM_RE = re.compile(r"[^a-zA-Z0-9\s!?']")
    WHITESPACE_RE = re.compile(r"\s+")

    def __init__(self, mode: str = "transformer"):
        if mode not in ("transformer", "tfidf"):
            raise ValueError("mode must be 'transformer' or 'tfidf'")
        self.mode = mode

    def _split_camel_hashtag(self, match: re.Match) -> str:
        tag = match.group(1)
        return re.sub(r"([a-z])([A-Z])", r"\1 \2", tag)

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""

        text = self.HTML_RE.sub(" ", text)
        text = self.URL_RE.sub(" ", text)
        text = self.MENTION_RE.sub(" ", text)
        text = self.IP_RE.sub(" ", text)
        text = self.WIKI_MARKUP_RE.sub(" ", text)
        text = self.HASHTAG_RE.sub(self._split_camel_hashtag, text)

        for pattern, replacement in self.OBFUSCATION_PATTERNS:
            text = pattern.sub(replacement, text)

        text = self.ELONGATED_CHAR_RE.sub(r"\1\1", text)
        text = self.MULTI_PUNCT_RE.sub(r"\1", text)

        tokens = text.split()
        normalized_tokens = []
        for tok in tokens:
            clean_tok_lower = tok.lower().strip(".,!?;:\"'()[]")
            if clean_tok_lower in self.SLANG_MAP:
                normalized_tokens.append(self.SLANG_MAP[clean_tok_lower])
            else:
                normalized_tokens.append(tok)
        text = " ".join(normalized_tokens)

        text = text.lower()
        if self.mode == "tfidf":
            text = self.NON_ALPHANUM_RE.sub(" ", text)

        return self.WHITESPACE_RE.sub(" ", text).strip()

    def transform_series(self, series: pd.Series) -> pd.Series:
        return series.map(self.clean_text)


class HateSpeechStreamSimulator:
    """
    Hybrid ensemble stream simulator combining fine-tuned DistilBERT
    and TF-IDF + Logistic Regression, matching the notebook architecture.
    """

    def __init__(
        self,
        cleaner: SocialMediaTextCleaner,
        tokenizer=None,
        transformer_model=None,
        tfidf_vec=None,
        lr_model=None,
        device: Optional[str] = None,
        bert_weight: float = 0.75,
        severe_threshold: float = 0.75,
        borderline_threshold: float = 0.40,
    ):
        self.cleaner = cleaner
        self.tokenizer = tokenizer
        self.model = transformer_model.eval() if transformer_model is not None else None
        self.tfidf_vec = tfidf_vec
        self.lr_model = lr_model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.bert_weight = bert_weight
        self.severe_threshold = severe_threshold
        self.borderline_threshold = borderline_threshold

    @property
    def has_transformer(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    @property
    def has_tfidf(self) -> bool:
        return self.tfidf_vec is not None and self.lr_model is not None

    def score_message(self, raw_message: str) -> Dict:
        t_start = time.perf_counter()
        clean_msg = self.cleaner.clean_text(raw_message)

        prob_bert: Optional[float] = None
        prob_lr: Optional[float] = None

        if self.has_transformer:
            inputs = self.tokenizer(
                clean_msg,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH,
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits
                prob_bert = float(torch.softmax(logits, dim=-1)[0, 1].cpu().item())

        if self.has_tfidf:
            X_vec = self.tfidf_vec.transform([clean_msg])
            prob_lr = float(self.lr_model.predict_proba(X_vec)[0, 1])

        if prob_bert is not None and prob_lr is not None:
            prob_final = self.bert_weight * prob_bert + (1.0 - self.bert_weight) * prob_lr
        elif prob_bert is not None:
            prob_final = prob_bert
        elif prob_lr is not None:
            prob_final = prob_lr
        else:
            raise RuntimeError("No model loaded. Train or load at least one model before scoring.")

        latency_ms = (time.perf_counter() - t_start) * 1000.0

        if prob_final >= self.severe_threshold:
            category = "HAINEUX (Severe)"
            action = "AUTO-BLOCK"
        elif prob_final >= self.borderline_threshold:
            category = "OFFENSANT (Borderline)"
            action = "HUMAN-REVIEW"
        else:
            category = "NORMAL"
            action = "ALLOW"

        return {
            "Raw Message": raw_message,
            "Cleaned Text": clean_msg,
            "Probability": round(prob_final, 4),
            "DistilBERT Prob": round(prob_bert, 4) if prob_bert is not None else None,
            "TF-IDF LR Prob": round(prob_lr, 4) if prob_lr is not None else None,
            "Predicted Tier": category,
            "Moderation Action": action,
            "Latency (ms)": round(latency_ms, 2),
        }

    def simulate_stream(self, messages: List[str]) -> pd.DataFrame:
        records = []
        for idx, msg in enumerate(messages, start=1):
            res = self.score_message(msg)
            res["Stream_ID"] = idx
            records.append(res)
        cols = [
            "Stream_ID",
            "Raw Message",
            "Cleaned Text",
            "Probability",
            "DistilBERT Prob",
            "TF-IDF LR Prob",
            "Predicted Tier",
            "Moderation Action",
            "Latency (ms)",
        ]
        return pd.DataFrame(records)[cols]


def load_saved_models(model_dir: Path = DEFAULT_MODEL_DIR) -> Tuple[Optional[object], Optional[object], Optional[object], Optional[object], Dict]:
    """Load saved TF-IDF + LogReg and DistilBERT artifacts if available."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tfidf_vec, lr_model = None, None
    tokenizer, transformer_model = None, None
    metadata: Dict = {}

    tfidf_path = model_dir / "tfidf_lr.joblib"
    if tfidf_path.exists():
        bundle = joblib.load(tfidf_path)
        tfidf_vec = bundle["tfidf_vect"]
        lr_model = bundle["lr_clf"]

    bert_dir = model_dir / "distilbert"
    if bert_dir.exists() and (bert_dir / "config.json").exists():
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(bert_dir))
        transformer_model = AutoModelForSequenceClassification.from_pretrained(str(bert_dir)).to(device)
        transformer_model.eval()

    meta_path = model_dir / "metadata.json"
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    return tokenizer, transformer_model, tfidf_vec, lr_model, metadata
