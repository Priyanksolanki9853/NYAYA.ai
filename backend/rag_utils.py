import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
CONSTITUTION_PATH = DATA_DIR / "constitution_of_india.json"
BNS_PATH = DATA_DIR / "bns_mapping.json"

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ARTICLE_REF_RE = re.compile(
    r"\b(?i:articles?|art\.?)\s+(\d{1,3}(?:[a-zA-Z]{1,2}|(?:\s+[A-Z]){1,2})?)\b"
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "of", "on", "or",
    "tell", "the", "to", "under", "what", "when", "where", "which", "who",
    "why", "with", "explain", "describe", "about", "indian", "constitution",
    "india", "law", "section", "say", "says", "mean", "means", "provisions",
    "case", "power", "certain", "matters", "respect",
}

DEFAULT_BNS_DATA: List[Dict[str, Any]] = [
    {
        "topic": "Murder",
        "ipc": "Section 302",
        "bns": "Section 103",
        "desc": "Punishment for murder. Retains death/life imprisonment and adds Section 103(2) for mob lynching.",
        "keywords": ["murder", "kill", "killed", "homicide", "hatya", "302", "103"],
    },
    {
        "topic": "Cheating",
        "ipc": "Section 420",
        "bns": "Section 318",
        "desc": "Cheating and dishonestly inducing delivery of property; replaces IPC 420 and covers cyber/online scams.",
        "keywords": ["cheating", "fraud", "scam", "cyber fraud", "dhoka", "420", "318"],
    },
    {
        "topic": "Rape",
        "ipc": "Section 375/376",
        "bns": "Section 63/64",
        "desc": "Sexual assault/rape provisions with stricter investigation timelines and victim identity protection.",
        "keywords": ["rape", "sexual assault", "375", "376", "63", "64"],
    },
    {
        "topic": "Theft",
        "ipc": "Section 378",
        "bns": "Section 303",
        "desc": "Theft of property; introduces community service as punishment for first-time petty theft under Rs 5,000.",
        "keywords": ["theft", "steal", "stolen", "robbery", "petty theft", "chori", "378", "303"],
    },
    {
        "topic": "Sedition (Acts Endangering Sovereignty)",
        "ipc": "Section 124A",
        "bns": "Section 152",
        "desc": "IPC 124A sedition is repealed and replaced by BNS Section 152 covering acts endangering sovereignty, unity, and integrity of India.",
        "keywords": ["sedition", "treason", "anti-national", "desh droh", "sovereignty", "124a", "152"],
    },
    {
        "topic": "Defamation",
        "ipc": "Section 499/500",
        "bns": "Section 356",
        "desc": "Criminal defamation; introduces community service as an alternative punishment.",
        "keywords": ["defamation", "libel", "slander", "reputation", "499", "500", "356"],
    },
    {
        "topic": "Mob Lynching",
        "ipc": "None",
        "bns": "Section 103(2)",
        "desc": "First-time explicit statutory offence for murder by a group of five or more persons on protected grounds; punishable by death or life imprisonment.",
        "keywords": ["mob", "lynching", "mob lynching", "group murder", "103(2)"],
    },
    {
        "topic": "Hit and Run",
        "ipc": "Section 304A",
        "bns": "Section 106(2)",
        "desc": "Causing death by rash/negligent driving and escaping without reporting to police/magistrate; carries up to 10 years imprisonment.",
        "keywords": ["hit and run", "accident", "rash driving", "negligent driving", "304a", "106(2)", "106"],
    },
]


def clean_text(text: str) -> str:
    """Normalize non-breaking spaces and excessive whitespace."""
    return _WHITESPACE_RE.sub(" ", text.replace("\xa0", " ")).strip()


def normalize_article_key(raw_article: Any) -> str:
    """Normalize article numbers like '239 A A' -> '239AA' and uppercase letters."""
    return re.sub(r"\s+", "", str(raw_article)).upper()


def format_article_label(raw_article: Any) -> str:
    """Return canonical display/vector ID such as 'Preamble' or 'Article 21A'."""
    key = normalize_article_key(raw_article)
    if key == "0" or key == "PREAMBLE":
        return "Preamble"
    return f"Article {key}"


def format_constitution_doc(item: Dict[str, Any]) -> Tuple[str, str]:
    """Return (doc_id, formatted_text) including the Article label for better embeddings."""
    doc_id = format_article_label(item.get("article", "unknown"))
    title = clean_text(str(item.get("title", "")))
    desc = clean_text(str(item.get("description", item.get("text", ""))))
    if doc_id == "Preamble":
        text = f"Preamble of the Constitution of India - {title}: {desc}"
    else:
        text = f"{doc_id} - {title}: {desc}"
    return doc_id, text


def _light_stem(token: str) -> str:
    """Lightweight suffix normalization for legal terms (e.g. consultation -> consult)."""
    if len(token) <= 4:
        return token
    for suffix in ("isation", "ization", "ation", "ments", "ment", "tions", "tion", "ies", "ing", "ers", "es", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            stem = token[: -len(suffix)]
            return stem + "y" if suffix == "ies" else stem
    return token


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenization with stopword removal and light stemming."""
    tokens = [_light_stem(t) for t in _TOKEN_RE.findall(text.lower())]
    filtered = [t for t in tokens if t not in STOPWORDS]
    return filtered if filtered else tokens


class ConstitutionKnowledgeBase:
    """Local exact-lookup + title-weighted BM25F lexical index over constitution_of_india.json."""

    def __init__(self, path: Path = CONSTITUTION_PATH) -> None:
        self.docs: List[Dict[str, str]] = []
        self.by_key: Dict[str, Dict[str, str]] = {}
        self.doc_freqs: Counter = Counter()
        self.doc_tokens: List[Counter] = []
        self.title_tokens: List[Counter] = []
        self.doc_lengths: List[int] = []
        self.avg_dl: float = 1.0
        self._load(path)

    def _load(self, path: Path) -> None:
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        total_len = 0
        for item in raw:
            key = normalize_article_key(item.get("article", ""))
            doc_id, text = format_constitution_doc(item)
            title = clean_text(str(item.get("title", "")))
            doc = {"id": doc_id, "key": key, "text": text, "title": title}
            self.docs.append(doc)
            self.by_key[key] = doc

            t_tokens = Counter(tokenize(f"{doc_id} {title}"))
            b_tokens = Counter(tokenize(text))
            self.title_tokens.append(t_tokens)
            self.doc_tokens.append(b_tokens)

            dl = sum(b_tokens.values())
            self.doc_lengths.append(dl)
            total_len += dl
            for term in b_tokens.keys():
                self.doc_freqs[term] += 1

        if self.docs:
            self.avg_dl = max(1.0, total_len / len(self.docs))

    def exact_lookup(self, query: str) -> List[Dict[str, str]]:
        """Extract explicit Article/Preamble citations from query and return exact docs."""
        hits: List[Dict[str, str]] = []
        seen = set()

        if "preamble" in query.lower() and "0" in self.by_key:
            doc = self.by_key["0"]
            hits.append(doc)
            seen.add(doc["id"])

        for match in _ARTICLE_REF_RE.finditer(query):
            ref_key = normalize_article_key(match.group(1))
            doc = self.by_key.get(ref_key)
            if doc and doc["id"] not in seen:
                hits.append(doc)
                seen.add(doc["id"])

        return hits

    def bm25_search(
        self,
        query: str,
        top_k: int = 5,
        k1: float = 1.5,
        b: float = 0.75,
        title_weight: float = 3.5,
    ) -> List[Tuple[Dict[str, str], float]]:
        """Score all Constitution documents with field-weighted BM25F (title boosted)."""
        if not self.docs:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        n_docs = len(self.docs)
        scored: List[Tuple[Dict[str, str], float]] = []
        for idx, doc in enumerate(self.docs):
            tf_body = self.doc_tokens[idx]
            tf_title = self.title_tokens[idx]
            dl = self.doc_lengths[idx]
            score = 0.0
            for term in q_tokens:
                tf = tf_body.get(term, 0) + title_weight * tf_title.get(term, 0)
                if tf == 0:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / self.avg_dl))
                score += idf * (tf * (k1 + 1.0)) / denom
            if score > 0:
                scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def _canonicalize_match_id(raw_id: str, kb: Optional[ConstitutionKnowledgeBase]) -> str:
    """Normalize legacy Pinecone IDs like '21' or '0' to 'Article 21' / 'Preamble'."""
    if raw_id.startswith("Article ") or raw_id == "Preamble":
        return raw_id
    key = normalize_article_key(raw_id)
    if kb and key in kb.by_key:
        return kb.by_key[key]["id"]
    return format_article_label(raw_id)


def hybrid_retrieve(
    query: str,
    kb: ConstitutionKnowledgeBase,
    pinecone_index: Any = None,
    embeddings: Any = None,
    top_k: int = 3,
    min_vector_score: float = 0.30,
) -> List[Dict[str, Any]]:
    """
    Hybrid retrieval combining:
      1. Exact Article / Preamble citation detection
      2. Dense vector similarity search (Pinecone + all-mpnet-base-v2) when online
      3. BM25 lexical search over constitution_of_india.json
    Merged via Reciprocal Rank Fusion (RRF).
    """
    rrf_k = 60
    fused: Dict[str, Dict[str, Any]] = {}

    def add_candidate(doc_id: str, text: str, rrf_delta: float, channel: str) -> None:
        if doc_id not in fused:
            fused[doc_id] = {"id": doc_id, "text": text, "score": 0.0, "channels": []}
        fused[doc_id]["score"] += rrf_delta
        if channel not in fused[doc_id]["channels"]:
            fused[doc_id]["channels"].append(channel)

    # 1. Exact Article/Preamble lookup gets strong priority boost
    exact_hits = kb.exact_lookup(query)
    for rank, doc in enumerate(exact_hits, start=1):
        add_candidate(doc["id"], doc["text"], 2.0 / (1 + rank), "exact")

    # 2. Dense vector retrieval (Pinecone)
    if pinecone_index is not None and embeddings is not None:
        try:
            q_vec = embeddings.embed_query(query)
            res = pinecone_index.query(vector=q_vec, top_k=max(top_k * 2, 5), include_metadata=True)
            rank = 0
            for match in res.get("matches", []):
                if match.get("score", 0.0) <= min_vector_score:
                    continue
                rank += 1
                doc_id = _canonicalize_match_id(str(match.get("id", "")), kb)
                text = match.get("metadata", {}).get("text", "")
                if not text and kb:
                    key = normalize_article_key(doc_id.replace("Article ", ""))
                    if doc_id == "Preamble":
                        key = "0"
                    if key in kb.by_key:
                        text = kb.by_key[key]["text"]
                add_candidate(doc_id, text, 1.0 / (rrf_k + rank), "vector")
        except Exception as e:
            print(f"DB Error: {e}")

    # 3. Lexical BM25 retrieval
    bm25_hits = kb.bm25_search(query, top_k=max(top_k * 2, 6))
    for rank, (doc, _) in enumerate(bm25_hits, start=1):
        add_candidate(doc["id"], doc["text"], 1.0 / (rrf_k + rank), "bm25")

    ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]


def load_bns_data(path: Path = BNS_PATH) -> List[Dict[str, Any]]:
    """Load BNS/IPC mappings from JSON, falling back to DEFAULT_BNS_DATA."""
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    return DEFAULT_BNS_DATA


def retrieve_bns(query: str, bns_data: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
    """Keyword, section-number, and topic overlap search for BNS/IPC mappings."""
    q_lower = query.lower()
    q_tokens = set(tokenize(query))
    scored: List[Tuple[Dict[str, Any], float]] = []

    for item in bns_data:
        score = 0.0
        topic = str(item.get("topic", "")).lower()
        ipc = str(item.get("ipc", "")).lower()
        bns = str(item.get("bns", "")).lower()
        desc = str(item.get("desc", "")).lower()
        keywords = [str(k).lower() for k in item.get("keywords", [])]

        if topic and topic in q_lower:
            score += 5.0
        for kw in keywords:
            if kw in q_lower:
                score += 4.0
        for sec_str in (ipc, bns):
            for num in re.findall(r"\d+[a-z]?", sec_str):
                if re.search(rf"\b{re.escape(num)}\b", q_lower):
                    score += 5.0

        desc_tokens = set(tokenize(f"{topic} {desc} {' '.join(keywords)}"))
        overlap = len(q_tokens & desc_tokens)
        score += overlap * 1.0

        if score > 0:
            scored.append((item, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [item for item, _ in scored[:top_k]]
