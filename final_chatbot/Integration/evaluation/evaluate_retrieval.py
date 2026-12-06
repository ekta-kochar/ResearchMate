"""Offline labelled PMID precision@k and recall@k; uses 70/20/10 ranking."""
from __future__ import annotations
import argparse,csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from database import PaperStore
from hybrid_ranking import rank

def metrics(retrieved:list[str], relevant:set[str], k:int)->dict:
    top=retrieved[:k]
    hits=sum(1 for identifier in top if identifier in relevant)
    return {'precision_at_k':hits/k, 'recall_at_k':hits/len(relevant) if relevant else 0.0}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--labels',default=str(Path(__file__).with_name('test_queries.csv')))
    parser.add_argument('--k',type=int,default=5)
    args=parser.parse_args()
    store=PaperStore(); results=[]
    with open(args.labels,newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            question=row['query'].strip()
            relevant=set(x.strip() for x in row['relevant_pmids'].split(';') if x.strip())
            if not question or not relevant: continue
            ranked=rank(store.search(question,k=100),question,top_n=args.k)
            outcome=metrics([m['record'].get('pmid','') for m in ranked],relevant,args.k)
            results.append(outcome)
            print(f'{question}: {outcome}')
    if not results:
        print('No labelled queries yet. Add real, verified relevant PMIDs to evaluation/test_queries.csv.')
        return
    for metric in ('precision_at_k','recall_at_k'):
        print(f'Mean {metric}: {sum(r[metric] for r in results)/len(results):.3f}')

if __name__=='__main__': main()
