"""Separate ChromaDB collection; cosine metric explicitly configured."""
from __future__ import annotations
import json
import chromadb
from config import DB_PATH, COLLECTION
from preprocessing import normalize_paper
from semantic_similarity import embed

class PaperStore:
    def __init__(self, path=None):
        self.client=chromadb.PersistentClient(path=str(path or DB_PATH))
        self.collection=self.client.get_or_create_collection(
            name=COLLECTION,metadata={'hnsw:space':'cosine'})
    def count(self):
        return self.collection.count()
    def upsert(self, records: list[dict]) -> int:
        papers=[normalize_paper(r) for r in records]
        papers=[p for p in papers if p['title']]
        if not papers: return 0
        by_id={p['id']:p for p in papers}
        papers=list(by_id.values())
        for i in range(0,len(papers),64):
            chunk=papers[i:i+64]
            documents=[(p['title']+'\n'+p['abstract']+'\nKeywords: '+', '.join(p['keywords']+p['mesh_terms'])).strip() for p in chunk]
            self.collection.upsert(ids=[p['id'] for p in chunk],documents=documents,
                                   embeddings=embed(documents),metadatas=[{'paper_json':json.dumps(p,ensure_ascii=False),'source':p['source']} for p in chunk])
        return len(papers)
    def search(self, query: str, k: int=50) -> list[dict]:
        if self.count()==0: return []
        response=self.collection.query(query_embeddings=embed([query]),n_results=min(k,self.count()),include=['metadatas','distances'])
        rows=[]
        for meta,dist in zip(response['metadatas'][0],response['distances'][0]):
            paper=json.loads(meta['paper_json'])
            # Cosine distance of normalized embeddings: similarity = 1 - distance.
            sim=max(0.0,min(1.0,1.0-float(dist)))
            rows.append({'record':paper,'distance':float(dist),'semantic_score':sim})
        return rows
    def all_records(self) -> list[dict]:
        result=self.collection.get(include=['metadatas'])
        return [json.loads(m['paper_json']) for m in result['metadatas']]
