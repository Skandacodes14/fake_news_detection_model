import sys
sys.path.insert(0, r'C:\Users\Skanda Datta H\Downloads\fake_news_detection_model-main\fake_news_detection_model-main\backend')
from app.nli_engine import _load_nli, _load_embedder, score_evidence

print('Testing local model loading...')

nli_model, nli_tokenizer, nli_id2label = _load_nli()
print('NLI model loaded:', nli_model is not None)
if nli_id2label:
    print('NLI labels:', nli_id2label)

embedder = _load_embedder()
print('Embedder loaded:', embedder is not None)

# Test actual inference with three controlled pairs
candidates = [
    {'title': 'Article A', 'snippet': 'The government announced a new fuel price cut.', 'publisher': 'Test', 'url': 'https://example.com/a', 'reliability': 1.0, 'similarity_score': 0.9},
    {'title': 'Article B', 'snippet': 'The government denied any fuel price cut.', 'publisher': 'Test', 'url': 'https://example.com/b', 'reliability': 1.0, 'similarity_score': 0.8},
    {'title': 'Article C', 'snippet': 'The weather is sunny today.', 'publisher': 'Test', 'url': 'https://example.com/c', 'reliability': 0.5, 'similarity_score': 0.3},
]
claim = 'The government announced a new fuel price cut.'

print()
print('Running NLI inference on three test cases...')
result = score_evidence(claim, candidates)
for r in result:
    print(f'  {r[\"title\"]}: stance={r[\"stance\"]}, confidence={r[\"stance_confidence\"]:.3f}, similarity={r[\"similarity_score\"]:.3f}')

# Verify it's not all neutral/degradation
all_neutral = all(r['stance'] == 'neutral' and r['stance_confidence'] == 0.0 for r in result)
if all_neutral:
    print('WARNING: All predictions are neutral (graceful degradation)')
else:
    print('SUCCESS: Real NLI inference produced')