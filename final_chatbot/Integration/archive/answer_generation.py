"""Groq grounded answer generation, independent of the UI."""
from __future__ import annotations
from config import GROQ_API_KEY,GROQ_MODEL

def answer(question: str, matches: list[dict], history: list[dict]|None=None) -> str:
    if not matches: return 'No papers were found to support an answer.'
    if not GROQ_API_KEY or GROQ_API_KEY=='replace_with_your_key':
        return 'Groq API key is not configured. Retrieval and ranking results are available above.'
    from groq import Groq
    context=[]
    for i,m in enumerate(matches[:5],1):
        paper=m['record']
        context.append(f'[{i}] {paper["title"]} ({paper.get("year") or "unknown year"})\n'
                       f'Authors: {", ".join(paper.get("authors") or [])}\n'
                       f'PMID: {paper.get("pmid") or "n/a"}; DOI: {paper.get("doi") or "n/a"}\n'
                       f'Abstract: {(paper.get("abstract") or "No abstract available")[:3000]}')
    system=('You are ResearchMate. Use ONLY the evidence supplied below for factual scientific claims. '
            'Cite supporting records by their exact identifiers [1], [2], etc. '
            'State uncertainty and limitations when records are insufficient. '
            'Do not invent papers, DOIs, citations, statistics, or findings.\n\n'
            +'\n\n'.join(context))
    messages=[{'role':'system','content':system}]
    for msg in (history or [])[-6:]:
        if msg.get('role') in ('user','assistant'):
            messages.append({'role':msg['role'],'content':str(msg.get('content',''))[:5000]})
    messages.append({'role':'user','content':question})
    response=Groq(api_key=GROQ_API_KEY).chat.completions.create(
        model=GROQ_MODEL,messages=messages,temperature=0.2,max_completion_tokens=1300)
    return response.choices[0].message.content or 'The model returned no text.'
