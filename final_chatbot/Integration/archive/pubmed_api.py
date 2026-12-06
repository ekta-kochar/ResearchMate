"""Fetch real PubMed records via NCBI E-utilities without API keys when permitted."""
from __future__ import annotations
import time
import xml.etree.ElementTree as ET
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from config import NCBI_EMAIL, NCBI_API_KEY
from preprocessing import normalize_paper

BASE='https://eutils.ncbi.nlm.nih.gov/entrez/eutils'

def _session():
    s=requests.Session()
    retry=Retry(total=3,backoff_factor=0.8,status_forcelist=[429,500,502,503,504],allowed_methods=['GET'])
    s.mount('https://',HTTPAdapter(max_retries=retry))
    s.headers.update({'User-Agent':f'ResearchMate/1.0 ({NCBI_EMAIL or "academic research prototype"})'})
    return s

def _request(session, endpoint, params):
    args={'tool':'ResearchMate'}
    if NCBI_EMAIL: args['email']=NCBI_EMAIL
    if NCBI_API_KEY: args['api_key']=NCBI_API_KEY
    args.update(params)
    r=session.get(f'{BASE}/{endpoint}',params=args,timeout=35)
    r.raise_for_status()
    return r

def _all_text(node):
    if node is None: return ''
    return ' '.join(' '.join(node.itertext()).split())

def _article(article):
    citation=article.find('MedlineCitation')
    if citation is None: return None
    info=citation.find('Article')
    if info is None: return None
    pmid=_all_text(citation.find('PMID'))
    title=_all_text(info.find('ArticleTitle'))
    abstracts=[_all_text(item) for item in info.findall('./Abstract/AbstractText')]
    abstract=' '.join(part for part in abstracts if part)
    keywords=[_all_text(item) for item in citation.findall('./KeywordList/Keyword')]
    mesh=[_all_text(item) for item in citation.findall('./MeshHeadingList/MeshHeading/DescriptorName')]
    authors=[]
    for a in info.findall('./AuthorList/Author'):
        collective=_all_text(a.find('CollectiveName'))
        person=' '.join(x for x in [_all_text(a.find('ForeName')),_all_text(a.find('LastName'))] if x)
        if collective or person: authors.append(collective or person)
    doi=''
    for article_id in article.findall('./PubmedData/ArticleIdList/ArticleId'):
        if article_id.attrib.get('IdType')=='doi': doi=_all_text(article_id); break
    year=''
    for path in ['./Journal/JournalIssue/PubDate/Year','./ArticleDate/Year']:
        year=_all_text(info.find(path))
        if year: break
    if not year:
        import re
        medline=_all_text(info.find('./Journal/JournalIssue/PubDate/MedlineDate'))
        found=re.search(r'\b(?:19|20)\d{2}\b',medline)
        if found: year=found.group()
    if not pmid or not title: return None
    return normalize_paper(dict(pmid=pmid,title=title,abstract=abstract,keywords=keywords,mesh_terms=mesh,
                                authors=authors,doi=doi,year=year,source='PubMed'))

def search_pubmed(query: str, max_results: int=20) -> list[dict]:
    """Search ESearch, fetch EFetch XML, retain keywords and MeSH (when available)."""
    if not query.strip(): return []
    session=_session()
    try:
        found=_request(session,'esearch.fcgi',{'db':'pubmed','term':query,'retmode':'json','retmax':max_results,'sort':'relevance'}).json()
        ids=found.get('esearchresult',{}).get('idlist',[])
        if not ids: return []
        # Avoid exceeding unkeyed NCBI requests/second.
        if not NCBI_API_KEY: time.sleep(0.4)
        xml=_request(session,'efetch.fcgi',{'db':'pubmed','id':','.join(ids),'retmode':'xml'}).content
        root=ET.fromstring(xml)
        records=[_article(a) for a in root.findall('.//PubmedArticle')]
        return [r for r in records if r is not None]
    finally:
        session.close()
