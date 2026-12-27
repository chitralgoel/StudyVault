import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import httpx
from fastapi.testclient import TestClient

from studyvault.config import Settings
from studyvault.embeddings import LocalEmbeddings
from studyvault.main import create_app
from studyvault.retrieval import Retriever
from studyvault.storage import DocumentStore
from test_m2 import make_pdf
from scripts.evaluate_retrieval import resolve_dataset, score_question, summarize


class FakeEmbedServer:
    def __init__(self, model="nomic-embed-text:latest"):
        self.name=model
        self.digest="test-digest-a"
        self.embed_requests=[]
        self.invalid=False
        self.fail=False
        self.change_during_embed=False

    def __call__(self, request):
        assert request.url.host=="127.0.0.1"
        if request.url.path=="/api/tags":
            return httpx.Response(200,json={"models":[{"name":self.name,"digest":self.digest}]})
        assert request.url.path=="/api/embed"
        body=json.loads(request.content); self.embed_requests.append(body)
        assert body["model"]==self.name and body["truncate"] is False and body["options"]["num_ctx"]==2048
        if self.fail:
            return httpx.Response(400,json={"error":"too long"})
        if self.invalid:
            return httpx.Response(200,json={"embeddings":[[0,0] for _ in body['input']]})
        def embed(text):
            assert text.startswith(('search_document: ','search_query: '))
            if 'paging' in text.lower(): return [4,0,0]
            if 'tcp' in text.lower(): return [0,5,0]
            return [0,0,6]
        if self.change_during_embed:
            self.digest="changed"
        return httpx.Response(200,json={"embeddings":[embed(s) for s in body["input"]]})


class M3Tests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'m3.sqlite3'
        self.server=FakeEmbedServer()
        self.settings=Settings()
        self.embeddings=LocalEmbeddings(self.settings,httpx.MockTransport(self.server))
        self.client=TestClient(create_app(self.settings,db_path=self.path,embedding_provider=self.embeddings),base_url='http://localhost')
        self.addCleanup(self.client.close)

    def upload(self,*pages,filename='notes.pdf'):
        r=self.client.post('/api/documents',files={'file':(filename,make_pdf(*pages),'application/pdf')})
        self.assertEqual(r.status_code,201,r.text)
        return r.json()

    def index(self,doc): return self.client.post(f"/api/documents/{doc['id']}/index")
    def search(self,q,docs,top_k=5): return self.client.post('/api/search',json={'question':q,'document_ids':[d['id'] for d in docs],'top_k':top_k})

    def test_missing_pages_and_old_database_compatibility(self):
        doc=self.upload('paging','', 'tcp','')
        self.assertEqual(doc['no_text_pages'],[2,4])
        self.assertEqual(self.client.get('/api/documents').json()[0]['no_text_pages'],[2,4])
        # Remove the new table to simulate an M2 database, then reopen it.
        with sqlite3.connect(self.path) as con: con.execute('DROP TABLE embeddings')
        self.assertEqual(self.index(doc).status_code,200)

    def test_index_and_exact_rank_and_reuse(self):
        doc=self.upload('tcp transport','paging memory','misc')
        self.assertEqual(self.search('Explain paging',[doc]).status_code,409)
        r=self.index(doc); self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()['indexed_chunks'],3); self.assertFalse(r.json()['reused']); self.assertEqual(r.json()['dimensions'],3)
        self.assertEqual(self.server.embed_requests[0]['input'][0],'search_document: tcp transport')
        with sqlite3.connect(self.path) as c:
            self.assertEqual(c.execute('SELECT count(*) FROM embeddings WHERE model=? AND model_digest=? AND dimensions=3 AND length(vector)=12', (self.server.name,self.server.digest)).fetchone()[0],3)
        r=self.index(doc); self.assertTrue(r.json()['reused']); self.assertEqual(len(self.server.embed_requests),1)
        ranked=self.search('Explain paging',[doc]).json()['results']
        self.assertEqual(ranked[0]['page'],2); self.assertAlmostEqual(ranked[0]['score'],1)
        self.assertEqual(self.server.embed_requests[-1]['input'],['search_query: Explain paging'])
        self.assertEqual(len(ranked),3)
        with TestClient(create_app(self.settings,db_path=self.path,embedding_provider=self.embeddings),base_url='http://localhost') as restarted:
            self.assertEqual(restarted.post('/api/search',json={'question':'tcp','document_ids':[doc['id']]}).json()['results'][0]['page'],1)

    def test_digest_change_requires_reindex(self):
        doc=self.upload('paging','tcp'); self.index(doc)
        self.server.digest='test-digest-b'
        self.assertEqual(self.search('tcp',[doc]).status_code,409)
        result=self.index(doc).json(); self.assertFalse(result['reused']); self.assertEqual(result['model_digest'],'test-digest-b')
        self.assertEqual(self.search('tcp',[doc]).status_code,200)

    def test_model_name_change_requires_reindex(self):
        doc=self.upload('paging','tcp'); self.index(doc)
        self.server.name='nomic-embed-text:v1.5'
        settings=Settings(embedding_model=self.server.name)
        emb=LocalEmbeddings(settings,httpx.MockTransport(self.server))
        with TestClient(create_app(settings,db_path=self.path,embedding_provider=emb),base_url='http://localhost') as changed:
            self.assertEqual(changed.post('/api/search',json={'question':'tcp','document_ids':[doc['id']]}).status_code,409)
            self.assertFalse(changed.post(f"/api/documents/{doc['id']}/index").json()['reused'])

    def test_partial_corpus_rejected_and_selection(self):
        first=self.upload('paging'); second=self.upload('tcp',filename='other.pdf'); self.index(first)
        self.assertEqual(self.search('tcp',[first,second]).status_code,409)
        self.index(second)
        self.assertEqual(self.search('tcp',[first,second]).json()['results'][0]['document_id'],second['id'])
        self.assertEqual(self.search('tcp',[first],1).json()['results'][0]['document_id'],first['id'])

    def test_invalid_vectors_and_failure_do_not_replace_previous_index(self):
        doc=self.upload('paging','tcp'); self.index(doc)
        self.server.digest='b'; self.server.invalid=True
        self.assertEqual(self.index(doc).status_code,502)
        self.server.invalid=False; self.server.fail=True
        self.assertEqual(self.index(doc).status_code,422)
        with sqlite3.connect(self.path) as c:
            self.assertEqual(c.execute('SELECT DISTINCT model_digest FROM embeddings').fetchall(),[('test-digest-a',)])

    def test_digest_change_mid_request(self):
        doc=self.upload('paging'); self.server.change_during_embed=True
        self.assertEqual(self.index(doc).status_code,409)
        with sqlite3.connect(self.path) as c:self.assertEqual(c.execute('SELECT count(*) FROM embeddings').fetchone()[0],0)

    def test_bad_selected_ids_and_missing_model(self):
        doc=self.upload('paging')
        self.assertEqual(self.search('tcp',[doc,doc]).status_code,422)
        self.assertEqual(self.search('tcp',[]).status_code,422)
        self.assertEqual(self.search('tcp',[{'id':'a'*64}]).status_code,404)
        self.server.name='different'
        self.assertEqual(self.index(doc).status_code,503)

    def test_corrupt_vector_requires_reindex(self):
        doc=self.upload('paging'); self.index(doc)
        with sqlite3.connect(self.path) as c:c.execute('UPDATE embeddings SET vector=?',(b'bad',))
        self.assertEqual(self.search('paging',[doc]).status_code,409)
        self.assertFalse(self.index(doc).json()['reused'])

    def test_evaluation_page_metrics(self):
        docs=[{'id':'a'*64,'filename':'notes.pdf','page_count':3}]
        questions=[{'id':str(i),'question':f'Question {i}','answerable':i<15,
                    'expected_pages':[{'filename':'notes.pdf','page':2}] if i<15 else []} for i in range(20)]
        ids,prepared=resolve_dataset({'corpus':[{'filename':'notes.pdf'}],'questions':questions},docs)
        self.assertEqual(ids,['a'*64])
        def result(page): return {'chunk_id':f'c{page}','document_id':ids[0],'filename':'notes.pdf','page':page,'score':0.9}
        rows=[score_question(q, [result(2)] if i==0 else [result(1),result(2)] if i==1 else [result(1)]) for i,q in enumerate(prepared)]
        summary=summarize(rows)
        self.assertEqual(summary['top1_hits'],1); self.assertEqual(summary['top5_hits'],2)
        self.assertEqual(len(summary['top1_misses']),14); self.assertEqual(len(summary['top5_misses']),13)
        self.assertIsNone(rows[-1]['hit_at_5'])
        with self.assertRaises(ValueError):resolve_dataset({'corpus':[{'filename':'notes.pdf'}],'questions':questions[:-1]},docs)


if __name__=='__main__':unittest.main()
