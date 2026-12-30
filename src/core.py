"""Claim-level verification. Retrieval receives only raw text."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports'
CACHE = ROOT / 'artifacts'
LABELS = ['SUPPORT','CONTRADICT','NEI']
SEED = 42
REV = '24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1'
NEG = set('not no never without neither nor lack lacks absent failed fails cannot'.split())
STOP = ENGLISH_STOP_WORDS - NEG

def read(name):
    with (ROOT/'data'/(name+'.jsonl')).open(encoding='utf8') as f:
        return [json.loads(line) for line in f]

def label(row):
    values = {a['label'] for group in row['evidence'].values() for a in group}
    if len(values)>1:
        raise ValueError('Mixed evidence for claim '+str(row['id']))
    return next(iter(values),'NEI')

def tokens(text):
    return re.findall(r'\w+', text.lower())

def terms(text):
    return [t for t in tokens(text) if t not in STOP]

class BM25:
    """Rank abstracts with BM25. Select a sentence within each by IDF coverage."""
    def __init__(self, docs):
        self.docs = docs
        postings = defaultdict(list)
        lengths = []
        for i,d in enumerate(docs):
            words = terms(d['title']+' '+' '.join(d['abstract']))
            lengths.append(len(words))
            for word,tf in Counter(words).items():
                postings[word].append((i,tf))
        norm = 1.5*(.25+.75*np.array(lengths)/np.mean(lengths))
        self.index, self.idf = {}, {}
        for word,entries in postings.items():
            idx,tf = np.array(entries).T
            weight = np.log(1+(len(docs)-len(idx)+.5)/(len(idx)+.5))
            self.idf[word] = weight
            self.index[word] = idx,weight*tf*2.5/(tf+norm[idx])

    def search(self, claim, k=5):
        query = set(terms(claim))
        scores = np.zeros(len(self.docs))
        for word in sorted(query):
            if word in self.index:
                idx,weights = self.index[word]
                scores[idx] += weights
        hits = []
        for i in np.argsort(-scores,kind='stable')[:k]:
            if scores[i]<=0:
                break
            doc = self.docs[i]
            def coverage(sentence):
                return sum(self.idf[t] for t in sorted(query.intersection(terms(sentence))))
            j,s = max(enumerate(doc['abstract']),key=lambda pair: coverage(pair[1]))
            hits.append(dict(doc=doc['doc_id'],title=doc['title'],sentence=s,
                             position=j,score=float(scores[i])))
        return hits

def pair(claim, hits):
    return (claim,hits[0]['sentence'] if hits else '')

def load_encoder(folder=None):
    import torch
    from transformers import BertModel, BertTokenizerFast
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    name = folder or 'allenai/scibert_scivocab_uncased'
    tok = BertTokenizerFast.from_pretrained(name,revision=REV)
    model = BertModel.from_pretrained(name,revision=REV).eval()
    return tok,model

def encode(pairs, encoder):
    """Mean of contextual tokens, excluding padding. Encoder weights stay fixed."""
    import torch
    tok,model = encoder
    vectors = []
    with torch.inference_mode():
        for i in range(0,len(pairs),16):
            a,b = zip(*pairs[i:i+16])
            x = tok(list(a),list(b),padding=True,truncation=True,max_length=128,return_tensors='pt')
            h = model(**x).last_hidden_state
            mask = x.attention_mask.unsqueeze(-1)
            vectors.append(((h*mask).sum(1)/mask.sum(1)).numpy())
    return np.vstack(vectors)

if __name__ == '__main__':
    import sys
    CACHE.mkdir(exist_ok=True)
    rows = read('claims_train') + read('claims_dev')
    index = BM25(read('corpus'))
    hits = [index.search(r['claim']) for r in rows]
    (CACHE/'hits.json').write_text(json.dumps(hits))
    encoder = load_encoder(sys.argv[1] if len(sys.argv)>1 else None)
    pairs = [pair(r['claim'],h) for r,h in zip(rows,hits)]
    np.save(CACHE/'vectors.npy',encode(pairs,encoder))
    print('Encoded',len(pairs))
