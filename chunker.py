import re
from typing import List, Dict, Any, Generator


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> List[str]:
    normalized = text.replace("\n", " ").strip()
    normalized = re.sub(r"\s+", " ", normalized)
    segs = _SENTENCE_SPLIT.split(normalized)
    return [s.strip() for s in segs if s.strip()]


def chunk_by_sentences(
    text: str, chunk_size: int, overlap: int
) -> Generator[Dict[str, Any], None, None]:
    sentences = split_sentences(text)
    if not sentences:
        return

    chunk_size_chars = chunk_size * 4
    overlap_chars = overlap * 4

    current: List[str] = []
    current_len = 0

    def flush() -> Dict[str, Any]:
        t = " ".join(current)
        return {"text": t, "num_tokens": estimate_tokens(t)}

    i = 0
    while i < len(sentences):
        sent = sentences[i]
        sent_tok = estimate_tokens(sent)
        sent_len = len(sent)

        if sent_tok > chunk_size:
            if current:
                yield flush()
                current, current_len = [], 0
            stride = chunk_size_chars - overlap_chars
            if stride <= 0:
                stride = 1
            for j in range(0, sent_len, stride):
                seg = sent[j : j + chunk_size_chars]
                if len(seg) < chunk_size_chars * 0.3:
                    break
                yield {"text": seg.strip(), "num_tokens": estimate_tokens(seg.strip())}
            i += 1
            continue

        if current_len + sent_len > chunk_size_chars and current:
            yield flush()
            retained: List[str] = []
            retained_len = 0
            for s in reversed(current):
                if retained_len + len(s) > overlap_chars:
                    break
                retained.insert(0, s)
                retained_len += len(s)
            current = retained
            current_len = retained_len

        current.append(sent)
        current_len += sent_len
        i += 1

    if current:
        yield flush()


def chunk_documents(
    entries: List[Dict[str, Any]],
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[Dict[str, Any]]:
    chunks = []

    for entry in entries:
        text = entry.get("text", "")
        if not text:
            continue

        num_tokens_est = estimate_tokens(text)

        if num_tokens_est <= chunk_size:
            chunk = {**entry}
            chunk["chunk_id"] = f"{entry['node_id']}_chunk_0" if entry.get("node_id") else f"chunk_0"
            chunk["chunk_index"] = 0
            chunk["num_chunks"] = 1
            chunk["text"] = text.strip()
            chunk["num_tokens"] = num_tokens_est
            chunks.append(chunk)
        else:
            num_chunks = 0
            for seg in chunk_by_sentences(text, chunk_size, overlap):
                chunk = {**entry}
                chunk["chunk_id"] = f"{entry['node_id']}_chunk_{num_chunks}" if entry.get("node_id") else f"chunk_{num_chunks}"
                chunk["chunk_index"] = num_chunks
                chunk["num_chunks"] = None
                chunk["text"] = seg["text"]
                chunk["num_tokens"] = seg["num_tokens"]
                chunk["start_offset"] = 0
                chunk["end_offset"] = len(seg["text"])
                chunks.append(chunk)
                num_chunks += 1

            for c in chunks[-num_chunks:]:
                c["num_chunks"] = num_chunks

    return chunks
