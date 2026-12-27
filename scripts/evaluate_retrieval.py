"""Evaluate a user-authored, frozen 15-positive/5-negative dataset on the local API."""
import argparse
import json
from pathlib import Path
import sys
import httpx


def resolve_dataset(dataset: dict, documents: list[dict]) -> tuple[list[str], list[dict]]:
    questions = dataset.get("questions", [])
    if len(questions) != 20 or sum(q.get("answerable") is True for q in questions) != 15 or sum(q.get("answerable") is False for q in questions) != 5:
        raise ValueError("Dataset must have exactly 15 answerable and 5 unanswerable questions.")
    if len({q.get("id") for q in questions}) != 20:
        raise ValueError("Question IDs must be unique.")
    corpus = dataset.get("corpus", [])
    if not 1 <= len(corpus) <= 20 or len({row['filename'] for row in corpus}) != len(corpus):
        raise ValueError("Specify 1–20 uniquely named corpus documents.")
    docs = {}
    for item in corpus:
        filename = item["filename"]
        requested_id = item.get("document_id") or item.get("observed_document_id")
        matches = [d for d in documents if d["filename"] == filename and (not requested_id or d["id"] == requested_id)]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous corpus document: {filename}; check exact ID and upload it.")
        docs[filename] = matches[0]
        if item.get("page_count") and item["page_count"] != matches[0]["page_count"]:
            raise ValueError(f"Page count changed for {filename}.")
    prepared = []
    for q in questions:
        if not isinstance(q.get("id"), str) or not q["id"].strip() or not isinstance(q.get("question"), str) or not q["question"].strip():
            raise ValueError("Each question needs a nonempty ID and question.")
        if q["question"].startswith("REPLACE"):
            raise ValueError("Replace every example question with your own.")
        pages = q.get("expected_pages", [])
        if not isinstance(pages, list) or bool(pages) != q["answerable"]:
            raise ValueError(f"Invalid expected pages for {q['id']}")
        expected = []
        for p in pages:
            d = docs.get(p.get("filename"))
            if d is None or type(p.get("page")) is not int or not 1 <= p["page"] <= d["page_count"]:
                raise ValueError(f"Invalid expected physical page for {q['id']}")
            expected.append({"document_id": d["id"], "filename": d["filename"], "page": p["page"]})
        prepared.append({**q, "expected_pages": expected})
    return [d["id"] for d in docs.values()], prepared


def score_question(question: dict, results: list[dict]) -> dict:
    expected = {(p["document_id"], p["page"]) for p in question["expected_pages"]}
    hits = [(r["document_id"], r["page"]) in expected for r in results[:5]]
    return {"id": question["id"], "question": question["question"], "answerable": question["answerable"],
        "expected_pages": question["expected_pages"], "hit_at_1": bool(hits and hits[0]) if question["answerable"] else None,
        "hit_at_5": any(hits) if question["answerable"] else None,
        "retrieved": [{k:r[k] for k in ("chunk_id", "document_id", "filename", "page", "score")} for r in results[:5]]}


def summarize(rows: list[dict]) -> dict:
    positives = [r for r in rows if r["answerable"]]
    return {"answerable_count":len(positives), "unanswerable_count":len(rows)-len(positives),
        "top1_hits":sum(r["hit_at_1"] for r in positives), "top5_hits":sum(r["hit_at_5"] for r in positives),
        "top1_page_hit_rate":sum(r["hit_at_1"] for r in positives)/len(positives),
        "top5_page_hit_rate":sum(r["hit_at_5"] for r in positives)/len(positives),
        "top1_misses":[r for r in positives if not r["hit_at_1"]], "top5_misses":[r for r in positives if not r["hit_at_5"]]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Your completed evaluation JSON file")
    parser.add_argument("--output", type=Path, default=Path("retrieval-results.json"))
    args=parser.parse_args()
    try:
        dataset=json.loads(args.dataset.read_text(encoding="utf-8"))
        with httpx.Client(base_url="http://127.0.0.1:8000", timeout=300, trust_env=False) as client:
            health=client.get("/health"); health.raise_for_status()
            response=client.get("/api/documents"); response.raise_for_status()
            ids, questions=resolve_dataset(dataset, response.json())
            identities=[]
            for doc_id in ids:
                response=client.post(f"/api/documents/{doc_id}/index"); response.raise_for_status(); identities.append(response.json())
            if len({(i['embedding_model'], i['model_digest'], i['dimensions']) for i in identities}) != 1:
                raise ValueError("Corpus index is inconsistent; re-index and retry.")
            rows=[]
            for question in questions:
                response=client.post("/api/search",json={"question":question["question"],"document_ids":ids,"top_k":5}); response.raise_for_status()
                row=score_question(question,response.json()["results"]); rows.append(row)
                print(f"{row['id']}: top-1={row['hit_at_1']}, top-5={row['hit_at_5']}",flush=True)
        result={"dataset_version":dataset.get("dataset_version"),"corpus":ids,"index":identities,"summary":summarize(rows),"questions":rows}
        args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
        s=result["summary"]
        print(f"Top-1: {s['top1_hits']}/{s['answerable_count']} ({s['top1_page_hit_rate']:.1%})")
        print(f"Top-5: {s['top5_hits']}/{s['answerable_count']} ({s['top5_page_hit_rate']:.1%})")
        for key in ('top1_misses','top5_misses'):
            print(f"{key}: " + (', '.join(r['id'] for r in s[key]) or 'none'))
            for row in s[key]:
                print(f"  {row['id']} {row['question']} | expected {[(p['filename'],p['page']) for p in row['expected_pages']]} | retrieved {[(r['filename'],r['page']) for r in row['retrieved']]}")
        print(f"Saved {args.output}. Unanswerable cases are not counted in retrieval hit rates; evaluate abstention in M4.")
    except (OSError, ValueError, KeyError, TypeError, httpx.HTTPError) as exc:
        detail=exc.response.text if isinstance(exc,httpx.HTTPStatusError) else str(exc)
        print(f"Evaluation stopped: {detail}",file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
