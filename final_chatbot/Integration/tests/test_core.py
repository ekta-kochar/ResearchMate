from preprocessing import normalize_paper,lexical_text
from hybrid_ranking import recency,rank,normalized_bm25
from evaluation.evaluate_retrieval import metrics
from retrieval_pipeline import retrieve

def test_normalization():
    p=normalize_paper({'pmid':'123','title':' A paper ','keywords':['Fly','fly'],'mesh_terms':['Drosophila']})
    assert p['id']=='pmid:123'
    assert p['keywords']==['Fly']
    assert 'Drosophila' in lexical_text(p)

def test_recency():
    assert recency('2026',now=2026)==1.0
    assert recency('2016',now=2026)==0.0
    assert recency('2030',now=2026)==0.0

def test_bm25_normalization():
    assert normalized_bm25([0,2,4])==[0,0.5,1.0]
    assert normalized_bm25([4])==[1.0]

def test_final_formula():
    papers=[{'record':normalize_paper({'pmid':'1','title':'Temperature adaptation in Drosophila',
                                       'abstract':'thermal selection','year':'2024','keywords':['temperature','adaptation']}),'semantic_score':.8},
            {'record':normalize_paper({'pmid':'2','title':'Cancer trial','abstract':'oncology','year':'2023'}),'semantic_score':.2}]
    out=rank(papers,'temperature adaptation Drosophila',now=2026)
    assert len(out)==2
    assert out[0]['record']['pmid']=='1'
    for item in out:
        expected=.70*item['semantic_score']+.20*item['keyword_score']+.10*item['recency_score']
        assert abs(item['final_score']-expected)<1e-10
        assert 'rrf_diagnostic' in item

def test_metrics():
    result=metrics(['1','2'],{'1','3'},2)
    assert result['precision_at_k']==.5
    assert result['recall_at_k']==.5

class FakeStore:
    def __init__(self,similarity):
        self.similarity=similarity
    def search(self,q,k):
        p=normalize_paper({'pmid':'99','title':'Drosophila temperature adaptation','year':'2026'})
        return [{'record':p,'semantic_score':self.similarity}]
    def count(self): return 1

def test_no_api_when_sufficient(monkeypatch):
    import retrieval_pipeline
    def fail(*args,**kwargs): raise AssertionError('API should not be called')
    monkeypatch.setattr(retrieval_pipeline,'search_pubmed',fail)
    output=retrieve('temperature adaptation',store=FakeStore(.85),threshold=.65,min_relevant=1)
    assert output['local_sufficient']
    assert not output['api_called']
