import sys
sys.path.insert(0, r'C:\Users\Skanda Datta H\Downloads\fake_news_detection_model-main\fake_news_detection_model-main\backend')
from app.nli_engine import score_evidence, _load_nli, _load_embedder

print('Loading NLI model...')
nli_model, nli_tokenizer, nli_id2label = _load_nli()
print('NLI model loaded:', nli_model is not None)
if nli_id2label:
    print('NLI labels:', nli_id2label)

print('Loading embedder...')
embedder = _load_embedder()
print('Embedder loaded:', embedder is not None)

print('Testing NLI scoring...')
candidates = [
    {'title': 'Article A', 'snippet': 'ISRO mission launch', 'publisher': 'The Hindu', 'url': 'https://thehindu.com', 'reliability': 0.95, 'similarity_score': 0.9},
    {'title': 'Article B', 'snippet': 'Mission delayed', 'publisher': 'Reuters', 'url': 'https://reuters.com', 'reliability': 1.0, 'similarity_score': 0.4},
]
claim = 'ISRO launch mission'
result = score_evidence(claim, candidates)
print('Scoring results:')
for r in result:
    print('  ', r['title'], ': stance=' + r['stance'], ', confidence=' + str(r['stance_confidence']), ', similarity=' + str(r['similarity_score']))

all_neutral = all(r['stance'] == 'neutral' and r['stance_confidence'] == 0.0 for r in result)
if all_neutral:
    print('WARNING: All predictions are neutral (graceful degradation)')
else:
    print('SUCCESS: Real NLI predictions produced')