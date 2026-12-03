"""Normalize papers from external APIs and build weighted lexical text."""
from __future__ import annotations
import re

def normalize_paper(record: dict) -> dict:
    doi = str(record.get('doi') or '').strip().lower().removeprefix('https://doi.org/')
    pmid = str(record.get('pmid') or '').strip()
    title = ' '.join(str(record.get('title') or '').split())
    abstract = ' '.join(str(record.get('abstract') or '').split())
    def unique(items):
        out=[]; seen=set()
        for item in items or []:
            val=' '.join(str(item).split())
            if val and val.casefold() not in seen:
                out.append(val); seen.add(val.casefold())
        return out
    authors=unique(record.get('authors'))
    keywords=unique(record.get('keywords'))
    mesh_terms=unique(record.get('mesh_terms'))
    year=str(record.get('year') or '')[:4]
    if not year.isdigit(): year=''
    key = ('pmid:'+pmid) if pmid else ('doi:'+doi if doi else 'title:'+re.sub(r'[^a-z0-9]+','-',title.casefold()).strip('-')[:160])
    return dict(id=key, pmid=pmid, doi=doi, title=title, abstract=abstract,
                year=year, authors=authors, keywords=keywords, mesh_terms=mesh_terms,
                source=record.get('source') or 'PubMed', url=record.get('url') or (f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/' if pmid else ''))

def lexical_text(paper: dict) -> str:
    """Emphasize title and keywords; include MeSH terms, which PubMed often supplies."""
    title=paper.get('title') or ''
    terms=' '.join((paper.get('keywords') or [])+(paper.get('mesh_terms') or []))
    return ' '.join([title, title, terms, terms, paper.get('abstract') or '']).strip()

def tokenize(text: str) -> list[str]:
    return re.findall(r'[a-z0-9]+',text.casefold())
