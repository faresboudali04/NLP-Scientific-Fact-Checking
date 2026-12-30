import unittest
from src.core import BM25, read, terms, label, tokens
from src.train import split,ranks

class Checks(unittest.TestCase):
    def test_negation(self):
        self.assertIn('not',terms('does NOT reduce'))
    def test_unknown(self):
        self.assertEqual(label({'evidence':{}}),'NEI')
    def test_search(self):
        index = BM25([dict(doc_id=1,title='trial',abstract=['Red.','Blue!'])])
        self.assertEqual(index.search('blue')[0]['position'],1)
        self.assertFalse(index.search('zzzzz'))
    def test_metrics(self):
        r = {'evidence':{'1':[dict(sentences=[0])],'2':[]}}
        self.assertEqual(ranks(r,[dict(doc=1,position=0)]),[.5,.5,1,1])
    def test_disjoint(self):
        a = read('claims_train')
        rows = a+read('claims_dev')
        parts = split(rows,len(a))
        self.assertEqual(len(parts[2]),300)
        keys = [{k for i in p for k in [tuple(tokens(rows[i]['claim'])),*rows[i]['cited_doc_ids']]} for p in parts]
        for i in range(3):
            for j in range(i):
                self.assertFalse(keys[i]&keys[j])
