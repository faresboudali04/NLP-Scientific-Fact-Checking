"""Run from the root with python -m streamlit run app/demo.py."""
import os
import joblib
import streamlit as st
from src.core import BM25, CACHE, OUT, read, load_encoder
from src.train import predict

st.set_page_config(page_title='SciFact | Evidence review',layout='wide')
st.title('Scientific claim review')
st.caption('SciFact  /  5,183 abstracts  /  English  •  Research prototype')
st.warning('These are model predictions. Check the paper before drawing a conclusion. Never use this for care decisions.')

@st.cache_resource
def index():
    return BM25(read('corpus'))

@st.cache_resource
def model(name):
    encoder = load_encoder(os.getenv('SCIBERT_DIR')) if name=='SciBERT' else None
    return joblib.load(CACHE/(name+'.joblib')),encoder

chosen = (OUT/'selected.txt').read_text().strip()
compare = st.checkbox('Compare both models',value=False)
claim = st.text_area('Enter one scientific claim',max_chars=600)
if st.button('Review evidence',type='primary'):
    if not claim.strip():
        st.error('Please enter a claim.')
        st.stop()
    hits = index().search(claim)
    if not hits:
        st.info('No matching terms. The system abstained before classification.')
        st.stop()
    labels = {'NEI':'Insufficient evidence','SUPPORT':'Supported','CONTRADICT':'Contradicted'}
    for name in [chosen]+([n for n in ('TFIDF','SciBERT') if n!=chosen] if compare else []):
        bundle,encoder = model(name)
        verdict = predict(bundle,claim,hits,encoder)
        st.subheader(name+'  ·  '+labels[verdict])
    st.caption('Only the first highlighted sentence enters the classifier. The rest are retrieval alternatives. BM25 scores measure term matching.')
    for i,h in enumerate(hits):
        st.write(f"{i+1}. {h['title']}")
        st.caption(f"Document {h['doc']}   /   Sentence {h['position']+1}   /   BM25 {h['score']:.2f}")
        st.info(h['sentence'])
