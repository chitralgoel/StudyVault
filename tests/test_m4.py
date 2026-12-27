import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient
import httpx

from studyvault.config import Settings
from studyvault.embeddings import LocalEmbeddings
from studyvault.main import create_app
from studyvault.ollama import LocalOllama
from studyvault.rag import budget_sources, RagError
from test_m2 import make_pdf
from test_m3 import FakeEmbedServer


class FakeGenerator:
    def __init__(self):
        self.mode='valid'
        self.requests=[]

    def __call__(self, request):
        self.requests.append(request)
        body=json.loads(request.content)
        assert request.url.path=='/api/generate'
        assert body['think'] is False and body['stream'] is False and body['options']['num_predict']==1024
        assert body['format']['required']==['insufficient_evidence','claims']
        inputs=json.loads(body['prompt'].split('INPUT JSON:\n')[1]); sources=inputs['sources']
        answer={'insufficient_evidence':False,'claims':[{'text':'Paging divides memory into blocks.','chunk_ids':[sources[0]['chunk_id']]}]}
        stop='stop'; tokens=400
        if self.mode=='bad_citation':answer['claims'][0]['chunk_ids']=['c_'+'f'*24]
        if self.mode=='wrong_id':answer['claims'][0]['chunk_ids']=['Page 1']
        if self.mode=='uncited':answer['claims'][0]['chunk_ids']=[]
        if self.mode=='abstain':answer={'insufficient_evidence':True,'claims':[]}
        if self.mode=='conflict':answer['insufficient_evidence']=True
        if self.mode=='empty':answer={'insufficient_evidence':False,'claims':[]}
        if self.mode=='length':stop='length'
        if self.mode=='overflow':tokens=body['options']['num_ctx']
        if self.mode=='missing_stat':tokens=None
        result={'done':True,'response':json.dumps(answer) if self.mode!='malformed' else 'not json','done_reason':stop,'eval_count':45,'eval_duration':1_000_000_000}
        if tokens is not None:result['prompt_eval_count']=tokens
        return httpx.Response(200,json=result)


class M4Tests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/'test.sqlite3'
        self.embed_server=FakeEmbedServer();self.gen_server=FakeGenerator();self.settings=Settings()
        self.emb=LocalEmbeddings(self.settings,httpx.MockTransport(self.embed_server));self.llm=LocalOllama(self.settings,httpx.MockTransport(self.gen_server))
        self.client=TestClient(create_app(self.settings,self.llm,self.path,self.emb),base_url='http://localhost')
        self.addCleanup(self.client.close)
        self.pdf=make_pdf('TCP uses a congestion window.','Paging divides memory into fixed-size blocks.','')
        r=self.client.post('/api/documents',files={'file':('notes.pdf',self.pdf,'application/pdf')});self.assertEqual(r.status_code,201,r.text);self.doc=r.json()
        self.assertEqual(self.client.post(f"/api/documents/{self.doc['id']}/index").status_code,200)

    def ask(self,question='Explain paging'):
        return self.client.post('/api/ask',json={'question':question,'document_ids':[self.doc['id']]})

    def test_grounded_answer_and_pdf_link(self):
        response=self.ask();self.assertEqual(response.status_code,200,response.text)
        r=response.json();self.assertEqual(r['status'],'answered');self.assertEqual(r['model'],'qwen3.5:4b');self.assertEqual(r['context_length'],8192)
        citation=r['citations'][0];self.assertEqual(citation['page'],2);self.assertEqual(citation['filename'],'notes.pdf');self.assertIn('Paging divides memory',citation['excerpt'])
        self.assertEqual(citation['pdf_url'],f"/api/documents/{self.doc['id']}/pdf#page=2")
        pdf=self.client.get(citation['pdf_url'].split('#')[0]);self.assertEqual(pdf.content,self.pdf);self.assertEqual(pdf.headers['content-type'],'application/pdf')
        self.assertEqual(r['claims'][0]['citations'][0],citation)

    def test_reject_invalid_citations_and_malformed_answers(self):
        for mode in ('bad_citation','wrong_id','uncited','empty','malformed','conflict'):
            self.gen_server.mode=mode
            with self.subTest(mode=mode):self.assertEqual(self.ask().status_code,502)

    def test_abstention(self):
        self.gen_server.mode='abstain';r=self.ask('unknown')
        self.assertEqual(r.status_code,200);self.assertEqual(r.json()['status'],'insufficient_evidence');self.assertEqual(r.json()['citations'],[])

    def test_truncated_or_unverified_context_is_rejected(self):
        for mode in ('length','overflow','missing_stat'):
            self.gen_server.mode=mode
            self.assertEqual(self.ask().status_code,502)

    def test_unindexed_documents_never_generate(self):
        self.embed_server.digest='changed'
        self.assertEqual(self.ask().status_code,409);self.assertEqual(len(self.gen_server.requests),0)

    def test_context_omission_and_prompt_budget(self):
        chunks=[{'chunk_id':'c_'+f'{i:024x}','text':'word '*235} for i in range(5)]
        prompt,selected,omitted=budget_sources('question',chunks,4096)
        self.assertLess(len(selected),len(chunks));self.assertGreater(len(selected),0)
        self.assertEqual(len(selected)+len(omitted),5)
        self.assertLessEqual(len(prompt.encode()),4096-1024-768)
        self.assertTrue(all(c['chunk_id'] not in prompt for c in chunks if c['chunk_id'] in omitted))
        with self.assertRaises(RagError):budget_sources('q'*5000,chunks,4096)

    def test_omitted_citation_is_rejected(self):
        # Direct service test makes the generator cite a retrieved chunk not included in prompt.
        from studyvault.rag import RagService
        from studyvault.ollama import Generation
        chunks=[{'chunk_id':'c_'+f'{i:024x}','text':'word '*235,'filename':'x.pdf','document_id':'a'*64,'page':i+1,'ordinal':1,'score':0.9} for i in range(5)]
        class R:
            def search(self,*args):return chunks
        class G:
            def generate(self,prompt,**kwargs):
                return Generation('qwen3.5:4b',json.dumps({'insufficient_evidence':False,'claims':[{'text':'not supported','chunk_ids':[chunks[-1]['chunk_id']]}]}),4096,0.1,100,20,10,'stop')
        with self.assertRaises(RagError):RagService(R(),G(),Settings(num_ctx=4096)).answer('question',['a'*64])

    def test_local_html_and_cross_site_writes(self):
        page=self.client.get('/');self.assertEqual(page.status_code,200);self.assertIn('StudyVault AI',page.text);self.assertIn('/api/ask',page.text);self.assertIn("connect-src 'self'",page.headers['content-security-policy'])
        self.assertEqual(self.client.post(f"/api/documents/{self.doc['id']}/index",headers={'Origin':'https://evil.example'}).status_code,403)
        self.assertEqual(self.client.get('/api/documents/'+'a'*64+'/pdf').status_code,404)


if __name__=='__main__':unittest.main()
