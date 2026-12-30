"""Fit on training only. Select the classifier on validation macro F1."""
from time import perf_counter
import sys
import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from .core import (read, label, tokens, terms, pair, encode, load_encoder,
                   BM25, CACHE, OUT, NEG, LABELS, SEED, json, np)

def split(rows,n):
    # Connected components prevent reusing cited papers or identical claims.
    parent = list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            i = parent[i]
        return i
    seen = {}
    for i,r in enumerate(rows):
        for key in [tuple(tokens(r['claim'])),*r['cited_doc_ids']]:
            parent[root(i)] = root(seen.setdefault(key,i))
    groups = np.array([root(i) for i in parent])
    keep = np.flatnonzero(~np.isin(groups[:n],groups[n:]))
    tr,va = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED)
                 .split(keep,groups=groups[keep]))
    return keep[tr],keep[va],np.arange(n,len(rows))

def cues(pairs,hits):
    features = []
    for (a,b),h in zip(pairs,hits):
        q,s = set(terms(a)),set(terms(b))
        features.append([len(q&s)/max(1,len(q)),bool(q&NEG),bool(s&NEG),
                         bool(q&NEG)!=bool(s&NEG),h[0]['score'] if h else 0])
    return np.array(features)

def features(name,pairs,hits,vec,bundle,fit=False):
    numeric = cues(pairs,hits)
    if fit:
        bundle['scale'] = StandardScaler().fit(numeric)
    extra = bundle['scale'].transform(numeric)
    if name=='SciBERT':
        if fit:
            bundle['dense'] = StandardScaler().fit(vec)
        return np.hstack([bundle['dense'].transform(vec),extra])
    a,b = zip(*pairs)
    if fit:
        bundle['tf'] = TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True).fit(a+b)
    ta,tb = bundle['tf'].transform(a),bundle['tf'].transform(b)
    return hstack([ta,tb,ta.multiply(tb),extra],format='csr')

def predict(bundle,claim,hits,encoder=None):
    pairs = [pair(claim,hits)]
    vec = encode(pairs,encoder) if bundle['name']=='SciBERT' else None
    x = features(bundle['name'],pairs,[hits],vec,bundle)
    return bundle['model'].predict(x)[0]

def ranks(row,h):
    gold = set(map(int,row['evidence']))
    rank = [i+1 for i,d in enumerate(h) if d['doc'] in gold]
    if not gold:
        return [np.nan]*4
    first = h[0]
    rationale = any(first['position'] in a['sentences']
                    for a in row['evidence'].get(str(first['doc']),[]))
    return [int(1 in rank)/len(gold),len(rank)/len(gold),1/min(rank) if rank else 0,int(rationale)]

def run(folder=None):
    train = read('claims_train')
    rows = train+read('claims_dev')
    tr,va,te = split(rows,len(train))
    pairs,hits = [],json.loads((CACHE/'hits.json').read_text())
    vec = np.load(CACHE/'vectors.npy')
    y = np.array([label(r) for r in rows])
    for r,h in zip(rows,hits):
        pairs.append(pair(r['claim'],h))
    frame = pd.DataFrame({'id':[r['id'] for r in rows],'gold':y,'split':'excluded'})
    for k,i in zip(['train','validation','test'],[tr,va,te]):
        frame.loc[i,'split'] = k
    frame.to_csv(OUT/'splits.csv',index=False)
    print(pd.crosstab(frame.split,frame.gold))
    result = frame.loc[te,['id','gold']].copy()
    result['doc'] = [hits[i][0]['doc'] for i in te]
    result['sentence_index'] = [hits[i][0]['position'] for i in te]
    cols = ['recall1','recall5','rr5','rationale_hit']
    result[cols] = [ranks(rows[i],hits[i]) for i in te]
    print(result[cols].mean())
    def subset(seq,idx):
        return [seq[i] for i in idx]
    models,grid = {},[]
    for name in ['TFIDF','SciBERT']:
        bundle = {'name':name}
        def matrix(idx,fit=False):
            return features(name,subset(pairs,idx),subset(hits,idx),vec[idx],bundle,fit)
        x,v = matrix(tr,True),matrix(va)
        best = -1
        for c in [.001,.01,.1,1,10]:
            clf = LogisticRegression(C=c,class_weight='balanced',max_iter=1500,random_state=SEED)
            clf.fit(x,y[tr])
            score = f1_score(y[va],clf.predict(v),average='macro')
            grid.append(dict(model=name,C=c,validation_F1=score))
            if score>best:
                best = score
                bundle.update(model=clf,validation=score)
        models[name] = bundle
        joblib.dump(bundle,CACHE/(name+'.joblib'))
    chosen = max(models,key=lambda m:models[m]['validation'])
    (OUT/'selected.txt').write_text(chosen+'\n')
    pd.DataFrame(grid).to_csv(OUT/'validation.csv',index=False)
    print('Validation choice',chosen)
    index = BM25(read('corpus'))
    summary = []
    for name,bundle in models.items():
        x = features(name,subset(pairs,te),subset(hits,te),vec[te],bundle)
        pred = bundle['model'].predict(x)
        result[name] = pred
        report = classification_report(y[te],pred,labels=LABELS,output_dict=True,zero_division=0)
        pd.DataFrame(report).T.to_csv(OUT/(name+'_metrics.csv'))
        cm = confusion_matrix(y[te],pred,labels=LABELS)
        pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(OUT/(name+'_matrix.csv'))
        encoder = load_encoder(folder) if name=='SciBERT' else None
        size = (CACHE/(name+'.joblib')).stat().st_size
        if encoder:
            size += sum(p.numel()*p.element_size() for p in encoder[1].parameters())
        times = []
        for i in [te[0],*te[:50]]:
            claim = rows[i]['claim']
            start = perf_counter()
            predict(bundle,claim,index.search(claim),encoder)
            times.append(1000*(perf_counter()-start))
        avg = report['macro avg']
        summary.append(dict(model=name,C=bundle['model'].C,val=bundle['validation'],
                            precision=avg['precision'],recall=avg['recall'],F1=avg['f1-score'],
                            accuracy=report['accuracy'],ms=np.median(times[1:]),
                            p95=np.percentile(times[1:],95),MB=size/1e6))
        print(name,cm,summary[-1])
    pd.DataFrame(summary).to_csv(OUT/'results.csv',index=False)
    result.to_csv(OUT/'predictions.csv',index=False)

if __name__=='__main__':
    run(sys.argv[1] if len(sys.argv)>1 else None)
