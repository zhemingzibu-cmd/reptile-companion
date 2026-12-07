"""Small sourced library: local retrieval first, optional persistent embedding RAG."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def chunks(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size - overlap) if text[i:i + size].strip()]


def terms(text: str) -> set[str]:
    text = text.lower()
    for word in ("请问", "年糕", "耶梦加得", "帮我", "怎么", "一下", "它的", "这个", "为什么"):
        text = text.replace(word, " ")
    result = set(re.findall(r"[a-z0-9_]{2,}", text))
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        result.update(run[i:i + 2] for i in range(len(run) - 1))
        result.update(c for c in run if c in "吃喂水蜕皮")
    return result


class Knowledge:
    def __init__(self, root: Path | None = None):
        self.root = root or ROOT
        self.library = self.root / "data" / "library"
        self.index_file = self.root / "data" / "knowledge_index.json"

    def records(self) -> list[dict[str, Any]]:
        records = json.loads((self.root / "knowledge" / "cards.json").read_text(encoding="utf-8"))
        if self.library.exists():
            for file in sorted(self.library.glob("*.json")):
                records.extend(json.loads(file.read_text(encoding="utf-8")))
        return records

    def fingerprint(self, records: list[dict[str, Any]]) -> str:
        return hashlib.sha256(json.dumps(records, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def add_document(self, name: str, data: bytes) -> int:
        if len(data) > 15 * 1024 * 1024:
            raise ValueError("资料文件请小于 15 MB。")
        suffix = Path(name).suffix.lower()
        if suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            if len(reader.pages) > 80:
                raise ValueError("单份资料最多 80 页，请先拆分。")
            pages = [(f"第 {i+1} 页", page.extract_text() or "") for i, page in enumerate(reader.pages)]
        elif suffix in (".txt", ".md"):
            pages = [("文字资料", data.decode("utf-8-sig", errors="replace"))]
        else:
            raise ValueError("目前支持 PDF、TXT、MD。")
        if sum(len(text) for _, text in pages) > 200_000:
            raise ValueError("资料文字过长，请拆分后导入。")
        digest = hashlib.sha256(data).hexdigest()
        records = []
        for location, text in pages:
            for i, piece in enumerate(chunks(text)):
                records.append({"id": f"user-{digest[:10]}-{len(records)}", "title": Path(name).name, "text": piece,
                                "keywords": "", "source": f"主人导入 · {Path(name).name}", "location": f"{location} · 片段 {i+1}",
                                "url": "", "checked": "主人提供，未经专业审核"})
        if not records:
            raise ValueError("没有提取到文字；扫描版 PDF 需要先做 OCR。")
        self.library.mkdir(parents=True, exist_ok=True)
        (self.library / f"{digest}.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        return len(records)

    def build_index(self, client: Any, model: str) -> int:
        records = self.records()
        if not model.strip() or len(records) > 300:
            raise ValueError("请填写 Embedding 模型，当前原型最多为 300 个片段建立索引。")
        vectors = []
        for i in range(0, len(records), 32):
            batch = client.embeddings.create(model=model, input=[r["text"] for r in records[i:i+32]])
            vectors.extend(item.embedding for item in sorted(batch.data, key=lambda item: item.index))
        if len(vectors) != len(records) or not vectors or not all(len(v) == len(vectors[0]) for v in vectors):
            raise ValueError("向量服务返回了不完整的结果，原索引未被替换。")
        result = {"model": model, "endpoint": str(client.base_url), "fingerprint": self.fingerprint(records), "vectors": vectors}
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.index_file.with_name(f"index-{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.index_file)
        return len(records)

    def index_status(self) -> str:
        if not self.index_file.exists():
            return "使用本地关键词查询"
        index = json.loads(self.index_file.read_text(encoding="utf-8"))
        if index["fingerprint"] != self.fingerprint(self.records()):
            return "资料有更新，请重建向量索引；当前使用关键词查询"
        return f'向量索引已就绪 · {index["model"]}'

    def search(self, query: str, client: Any = None, limit: int = 3) -> dict[str, Any]:
        if not query.strip():
            return {"method": "本地关键词", "matches": []}
        records = self.records()
        method = "本地关键词"
        scored = []
        index = json.loads(self.index_file.read_text(encoding="utf-8")) if self.index_file.exists() else None
        if client and index and index["fingerprint"] == self.fingerprint(records) and index["endpoint"] == str(client.base_url):
            vector = client.embeddings.create(model=index["model"], input=query).data[0].embedding
            for record, other in zip(records, index["vectors"]):
                if len(vector) != len(other):
                    raise ValueError("向量维度不一致，请重建索引。")
                norm = math.sqrt(sum(x*x for x in vector) * sum(y*y for y in other))
                score = sum(x*y for x, y in zip(vector, other)) / norm if norm else 0
                if score >= .35:
                    scored.append((score, record))
            method = "向量检索"
        else:
            query_terms = terms(query)
            for record in records:
                record_terms = terms(record["title"] + " " + record["text"] + " " + record.get("keywords", ""))
                overlap = query_terms & record_terms
                score = len(overlap) / max(len(query_terms), 1)
                if overlap and score >= .09:
                    scored.append((score, record))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return {"method": method, "matches": [{**record, "score": round(score, 3)} for score, record in scored[:limit]]}
