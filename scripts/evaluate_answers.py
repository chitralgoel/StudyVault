"""Run M4 on your frozen dataset; record results for manual evidence review."""
import argparse
import json
from pathlib import Path
import sys
import httpx
from evaluate_retrieval import resolve_dataset


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, default=Path('answer-evaluation-results.json'))
    args=parser.parse_args()
    try:
        dataset=json.loads(args.dataset.read_text(encoding='utf-8'))
        with httpx.Client(base_url='http://127.0.0.1:8000',timeout=360,trust_env=False) as client:
            response=client.get('/api/documents');response.raise_for_status()
            ids,questions=resolve_dataset(dataset,response.json())
            for doc_id in ids:
                response=client.post(f'/api/documents/{doc_id}/index');response.raise_for_status()
            rows=[]
            for q in questions:
                response=client.post('/api/ask',json={'question':q['question'],'document_ids':ids})
                if response.is_success:
                    result=response.json()
                    status=result['status']
                else:
                    result={'http_status':response.status_code,'error':response.text};status='error'
                rows.append({'id':q['id'],'question':q['question'],'answerable':q['answerable'],
                    'expected_pages':q['expected_pages'],'expected_answer':q.get('expected_answer'),
                    'status':status,'result':result,'manual_review':{'answer_correct':None,'citations_support_claims':None,'notes':''}})
                print(f"{q['id']}: {status}",flush=True)
                # Checkpoint after each request so slow laptop runs can be inspected even if interrupted.
                args.output.write_text(json.dumps({'dataset_version':dataset.get('dataset_version'),'questions':rows,'complete':False},indent=2,ensure_ascii=False),encoding='utf-8')
        positives=[r for r in rows if r['answerable']]; negatives=[r for r in rows if not r['answerable']]
        summary={'answerable_count':len(positives),'answerable_answered':sum(r['status']=='answered' for r in positives),
            'unanswerable_count':len(negatives),'unanswerable_abstained':sum(r['status']=='insufficient_evidence' for r in negatives),
            'unanswerable_answered':sum(r['status']=='answered' for r in negatives),'errors':[r['id'] for r in rows if r['status']=='error']}
        args.output.write_text(json.dumps({'dataset_version':dataset.get('dataset_version'),'questions':rows,'complete':True,
            'summary':summary},indent=2,ensure_ascii=False),encoding='utf-8')
        print(json.dumps(summary,indent=2));print('Review correctness and citation support by hand in the output. HTTP errors do not count as abstention.');return 0
    except (OSError,ValueError,KeyError,TypeError,httpx.HTTPError) as exc:
        print(f'Evaluation stopped: {exc}',file=sys.stderr);return 1


if __name__=='__main__':raise SystemExit(main())
