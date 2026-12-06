"""Standalone Streamlit ResearchMate. Launch: python -m streamlit run app.py"""
from __future__ import annotations
import pandas as pd
import streamlit as st
from config import SEMANTIC_THRESHOLD, MIN_RELEVANT_PAPERS
from database import PaperStore
from retrieval_pipeline import retrieve
from answer_generation import answer

st.set_page_config(page_title='ResearchMate — Integration',page_icon='📚',layout='wide')
st.title('ResearchMate | Research Assistant')
st.caption('Local-first ChromaDB + PubMed | MiniLM | keyword-aware BM25 / TF-IDF | 70/20/10 ranking | Groq')

@st.cache_resource
def store_resource():
    return PaperStore()

try:
    store=store_resource()
except Exception as e:
    st.error(f'Unable to initialize ChromaDB: {e}')
    st.stop()

with st.sidebar:
    st.header('Retrieval settings')
    st.metric('Papers stored',store.count())
    threshold=st.slider('Semantic threshold',0.30,0.95,
                        float(max(0.30,min(0.95,SEMANTIC_THRESHOLD))),0.05)
    minimum=st.number_input('Minimum relevant local papers',min_value=1,max_value=10,value=MIN_RELEVANT_PAPERS)
    allow_api=st.checkbox('Search PubMed if local evidence is insufficient',value=True)
    refresh=st.checkbox('Force fresh PubMed search if below threshold',value=False)
    top_n=st.slider('Papers shown',1,20,10)
    show_rrf=st.checkbox('Show RRF diagnostic (not used for ranking)',value=False)
    st.caption('Final score = 70% semantic + 20% keywords (BM25 + TF-IDF) + 10% recency.')
    st.caption('The similarity threshold is experimental; evaluate before deployment.')

if 'messages' not in st.session_state:
    st.session_state.messages=[]
for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

question=st.chat_input('Ask a research question…')
if question:
    history=st.session_state.messages.copy()
    st.session_state.messages.append({'role':'user','content':question})
    with st.chat_message('user'):
        st.markdown(question)
    with st.chat_message('assistant'):
        try:
            with st.spinner('Checking the local paper collection and PubMed fallback…'):
                result=retrieve(question,store=store,threshold=threshold,min_relevant=int(minimum),
                                online=allow_api,force_refresh=refresh,top_n=top_n)
            st.info(result['status'])
            st.caption(f"Best local semantic similarity: {result['best_local_similarity']:.3f} | "
                       f"Locally relevant papers before API: {result['local_relevant_count']} | "
                       f"Stored papers now: {result['db_count']}")
            matches=result['matches']
            if matches:
                rows=[]
                for m in matches:
                    p=m['record']
                    item={'Rank':m['rank'],'Title':p['title'],'Year':p['year'],'PMID':p['pmid'],
                          'Final 70/20/10':round(m['final_score'],3),
                          'Semantic':round(m['semantic_score'],3),
                          'Keyword (20%)':round(m['keyword_score'],3),
                          'BM25 raw':round(m['bm25_score'],3),
                          'BM25 normalized':round(m['bm25_normalized'],3),
                          'TF-IDF':round(m['tfidf_score'],3),
                          'Recency':round(m['recency_score'],3),
                          'Keywords':', '.join(p['keywords']),
                          'MeSH':', '.join(p['mesh_terms']),
                          'URL':p['url']}
                    if show_rrf: item['RRF diagnostic']=round(m['rrf_diagnostic'],5)
                    rows.append(item)
                st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
                with st.spinner('Generating a grounded answer with Groq…'):
                    response=answer(question,matches,history)
            else:
                response='No papers are available. Try a broader question or enable PubMed fallback.'
            st.markdown(response)
        except Exception as exc:
            response='The request failed. Check the local terminal for the specific error.'
            st.error(f'{response}\n\n{exc}')
    st.session_state.messages.append({'role':'assistant','content':response})
