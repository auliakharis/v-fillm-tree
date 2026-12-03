# Benchmark results

Snapshot of 2026-12-03 11:06. Every number comes from `script/benchmark/analyze_results.py` on the result files under
`output_llm/full/` (metric questions) and `output_llm/full_random/` (random-tree questions). A cell is correct when the final
answer is within 1% of the ground truth. Each dataset has 90 single-turn and 90 multi-turn questions. Metric questions are
45 `named` + 45 `expanded` (the same questions, matched by `pair_id`); random-tree questions are 90 `random` (depth 1-7).

Regenerate a section with:

```bash
python3 script/benchmark/analyze_results.py output_llm/full/*/eval_results_*.json          # metric questions
python3 script/benchmark/analyze_results.py output_llm/full_random/*/eval_results_*.json   # random-tree questions
```

## Status: what is in and what is missing

| Run | Models | real | counterfactual | synthetic |
|---|---|---|---|---|
| Local GPU (vLLM, 5060 Ti), metric questions | Qwen3.5-4B, Qwen3.5-9B (FP8), gemma-4-12B (QAT w4a16) | done | done | done |
| Local GPU, random-tree questions (jobs 7567-7569) | Qwen3.5-4B, Qwen3.5-9B (FP8), gemma-4-12B (QAT w4a16) | done | done | done |
| CSCS API grid, metric questions | gemma-4-31B, Apertus-v1.5-70B | done | done | **running** |
| | Qwen3.8-27B-FP8 | **crashed** | done | **running** |
| | gpt-oss-120b | **crashed** | **crashed** | **running** |
| Local GPU, metric questions | Ministral-3-8B (job 7499) | failed at start-up: KV cache does not fit `MAX_LEN=32768` (needs `MAX_LEN` ≈ 28672) | | |
| | Apertus-8B (job 7490) | failed: scratch quota full while downloading (since fixed) | | |

The API crashes are `AttributeError: 'NoneType' object has no attribute 'strip'`: the API returned an empty message
(`content` = None) and the eval calls `.strip()` on it (see `output_llm/full/grid_api.log`). Random-tree questions have
not been run on the API models yet.

## Summary: metric vs random-tree questions (local models, all three datasets pooled)

| Model | Metric single | Metric multi-turn | Random single | Random multi-turn |
|---|---|---|---|---|
| Qwen3.5-4B | 50.7% (137/270) | 74.4% (201/270) | 70.0% (189/270) | 78.5% (212/270) |
| Qwen3.5-9B | 43.0% (116/270) | 70.7% (191/270) | 60.7% (164/270) | 75.9% (205/270) |
| gemma-4-12B | 54.8% (148/270) | 81.9% (221/270) | 70.4% (190/270) | 79.3% (214/270) |

- **Random-tree single-turn questions are 15-18 points easier than metric ones**, even though they go just as deep in
  arithmetic: the hard part of metric questions is knowing the formula (see named vs expanded below), not the arithmetic.
- **Multi-turn closes most of the gap on metric questions** (+21 to +28 points) but helps less on random trees (+8 to
  +15), whose chains are short (about 40% are a single turn).
- **Qwen3.5-9B is below Qwen3.5-4B on both question sets**, so it is not specific to one kind of question.

## Notes for reading the numbers

- **45 questions per cell** (90 for random). A 10-point difference between two cells is within noise; trust patterns
  that repeat across datasets and models.
- **Expanded beats named almost everywhere**, most clearly on single-turn questions. On named questions models have to
  know the formula; expanded questions give it.
- **Multi-turn is above single-turn for most models.** Earlier answers stay in the conversation (the model's own, not
  the correct ones), so a mistake in an early turn carries forward.
- **Accuracy falls with depth on single-turn metric questions, much less on multi-turn.** Single-turn named questions
  drop from ~90-100% at depth 0-1 to 0-30% at depth 6+ for every model except Qwen3.8-27B; the multi-turn version of the
  same deep questions stays at 55-90%. Depth 8+ cells have only 4-16 questions, so read them as a direction. On random
  trees the drop with depth is mild, and gemma-4-12B shows none.
- **Memorisation looks rare.** On counterfactual data, almost no wrong answer equals the answer on the real numbers
  (at most 2 per model and condition, on both question sets).
- **Random-tree growth questions are partly a wording problem.** Random questions do not say "answer as a decimal", and
  most wrong growth answers are exactly ×100 off (a percentage instead of a decimal: the `scale x10^2` errors, 12-29 per
  model and condition). Their low growth accuracy (18-48%) says more about the question than about the arithmetic.
  Left as is for now.
- **Random-tree `mul` questions (an amount times a rate, e.g. revenue scaled by the tax rate) are the other weak
  spot**: 21-31% single-turn, 51-69% multi-turn. Their wording ("result of X scaled by Y") is the least natural.

## Metric questions (`output_llm/full/`)

### Accuracy (final answer within 1%)

| model | dataset | single-named | single-expanded | mt-named | mt-expanded |
|---|---|---|---|---|---|
| Apertus-v1.5-70B | real | 13/45 (29%) | 21/45 (47%) | 11/45 (24%) | 27/45 (60%) |
| Apertus-v1.5-70B | counterfactual | 14/45 (31%) | 17/45 (38%) | 21/45 (47%) | 28/45 (62%) |
| Apertus-v1.5-70B | synthetic | - | - | - | - |
| Qwen3.5-4B | real | 24/45 (53%) | 25/45 (56%) | 33/45 (73%) | 34/45 (76%) |
| Qwen3.5-4B | counterfactual | 21/45 (47%) | 22/45 (49%) | 30/45 (67%) | 37/45 (82%) |
| Qwen3.5-4B | synthetic | 16/45 (36%) | 29/45 (64%) | 30/45 (67%) | 37/45 (82%) |
| Qwen3.5-9B | real | 20/45 (44%) | 20/45 (44%) | 27/45 (60%) | 38/45 (84%) |
| Qwen3.5-9B | counterfactual | 17/45 (38%) | 22/45 (49%) | 30/45 (67%) | 34/45 (76%) |
| Qwen3.5-9B | synthetic | 11/45 (24%) | 26/45 (58%) | 31/45 (69%) | 31/45 (69%) |
| Qwen3.8-27B-FP8 | real | - | - | - | - |
| Qwen3.8-27B-FP8 | counterfactual | 37/45 (82%) | 35/45 (78%) | 36/45 (80%) | 40/45 (89%) |
| Qwen3.8-27B-FP8 | synthetic | - | - | - | - |
| gemma-4-12B-it-qat-w4a16-ct | real | 16/45 (36%) | 28/45 (62%) | 33/45 (73%) | 35/45 (78%) |
| gemma-4-12B-it-qat-w4a16-ct | counterfactual | 19/45 (42%) | 31/45 (69%) | 34/45 (76%) | 40/45 (89%) |
| gemma-4-12B-it-qat-w4a16-ct | synthetic | 22/45 (49%) | 32/45 (71%) | 38/45 (84%) | 41/45 (91%) |
| gemma-4-31B-it | real | 31/45 (69%) | 37/45 (82%) | 42/45 (93%) | 42/45 (93%) |
| gemma-4-31B-it | counterfactual | 35/45 (78%) | 39/45 (87%) | 38/45 (84%) | 38/45 (84%) |
| gemma-4-31B-it | synthetic | - | - | - | - |

### Accuracy by question pattern (all datasets, both styles)

| model | condition | average | cagr | change | growth | maximum | minimum | value |
|---|---|---|---|---|---|---|---|---|
| Apertus-v1.5-70B | single | 7/32 (22%) | 2/8 (25%) | 14/48 (29%) | - | 12/36 (33%) | 15/32 (47%) | 15/24 (62%) |
| Apertus-v1.5-70B | mt | 11/32 (34%) | 2/8 (25%) | 15/48 (31%) | - | 23/36 (64%) | 23/32 (72%) | 13/24 (54%) |
| Qwen3.5-4B | single | 19/56 (34%) | 3/12 (25%) | 29/60 (48%) | 1/2 (50%) | 27/54 (50%) | 25/40 (62%) | 33/46 (72%) |
| Qwen3.5-4B | mt | 37/56 (66%) | 8/12 (67%) | 39/60 (65%) | 2/2 (100%) | 42/54 (78%) | 34/40 (85%) | 39/46 (85%) |
| Qwen3.5-9B | single | 15/56 (27%) | 4/12 (33%) | 24/60 (40%) | 1/2 (50%) | 23/54 (43%) | 21/40 (52%) | 28/46 (61%) |
| Qwen3.5-9B | mt | 35/56 (62%) | 8/12 (67%) | 36/60 (60%) | 2/2 (100%) | 45/54 (83%) | 32/40 (80%) | 33/46 (72%) |
| Qwen3.8-27B-FP8 | single | 11/16 (69%) | 3/4 (75%) | 19/24 (79%) | - | 15/18 (83%) | 14/16 (88%) | 10/12 (83%) |
| Qwen3.8-27B-FP8 | mt | 14/16 (88%) | 4/4 (100%) | 20/24 (83%) | - | 17/18 (94%) | 12/16 (75%) | 9/12 (75%) |
| gemma-4-12B-it-qat-w4a16-ct | single | 19/56 (34%) | 11/12 (92%) | 34/60 (57%) | 2/2 (100%) | 23/54 (43%) | 24/40 (60%) | 35/46 (76%) |
| gemma-4-12B-it-qat-w4a16-ct | mt | 42/56 (75%) | 11/12 (92%) | 45/60 (75%) | 2/2 (100%) | 49/54 (91%) | 34/40 (85%) | 38/46 (83%) |
| gemma-4-31B-it | single | 23/32 (72%) | 8/8 (100%) | 34/48 (71%) | - | 25/36 (69%) | 30/32 (94%) | 22/24 (92%) |
| gemma-4-31B-it | mt | 31/32 (97%) | 6/8 (75%) | 37/48 (77%) | - | 32/36 (89%) | 32/32 (100%) | 22/24 (92%) |

### Accuracy by expression depth (all datasets)

Depth of the bound expression tree, named concepts counted expanded. Multi-turn rows use the depth of the original question, not the number of turns.

| model | condition | depth 0-1 | depth 2-3 | depth 4-5 | depth 6-7 | depth 8-9 | depth 10+ |
|---|---|---|---|---|---|---|---|
| Apertus-v1.5-70B | single-named | 11/12 (92%) | 13/22 (59%) | 3/16 (19%) | 0/22 (0%) | 0/8 (0%) | 0/10 (0%) |
| Apertus-v1.5-70B | single-expanded | 10/12 (83%) | 15/22 (68%) | 6/16 (38%) | 6/22 (27%) | 1/8 (12%) | 0/10 (0%) |
| Apertus-v1.5-70B | mt-named | 8/12 (67%) | 12/22 (55%) | 6/16 (38%) | 5/22 (23%) | 0/8 (0%) | 1/10 (10%) |
| Apertus-v1.5-70B | mt-expanded | 9/12 (75%) | 16/22 (73%) | 9/16 (56%) | 13/22 (59%) | 3/8 (38%) | 5/10 (50%) |
| Qwen3.5-4B | single-named | 14/14 (100%) | 24/33 (73%) | 8/25 (32%) | 10/34 (29%) | 1/13 (8%) | 4/16 (25%) |
| Qwen3.5-4B | single-expanded | 13/14 (93%) | 26/33 (79%) | 11/25 (44%) | 12/34 (35%) | 6/13 (46%) | 8/16 (50%) |
| Qwen3.5-4B | mt-named | 14/14 (100%) | 27/33 (82%) | 17/25 (68%) | 21/34 (62%) | 3/13 (23%) | 11/16 (69%) |
| Qwen3.5-4B | mt-expanded | 14/14 (100%) | 30/33 (91%) | 17/25 (68%) | 27/34 (79%) | 6/13 (46%) | 14/16 (88%) |
| Qwen3.5-9B | single-named | 10/14 (71%) | 26/33 (79%) | 7/25 (28%) | 3/34 (9%) | 1/13 (8%) | 1/16 (6%) |
| Qwen3.5-9B | single-expanded | 11/14 (79%) | 22/33 (67%) | 14/25 (56%) | 6/34 (18%) | 7/13 (54%) | 8/16 (50%) |
| Qwen3.5-9B | mt-named | 13/14 (93%) | 24/33 (73%) | 13/25 (52%) | 24/34 (71%) | 5/13 (38%) | 9/16 (56%) |
| Qwen3.5-9B | mt-expanded | 12/14 (86%) | 25/33 (76%) | 19/25 (76%) | 26/34 (76%) | 6/13 (46%) | 15/16 (94%) |
| Qwen3.8-27B-FP8 | single-named | 5/6 (83%) | 10/11 (91%) | 4/8 (50%) | 10/11 (91%) | 3/4 (75%) | 5/5 (100%) |
| Qwen3.8-27B-FP8 | single-expanded | 6/6 (100%) | 9/11 (82%) | 6/8 (75%) | 10/11 (91%) | 2/4 (50%) | 2/5 (40%) |
| Qwen3.8-27B-FP8 | mt-named | 5/6 (83%) | 8/11 (73%) | 5/8 (62%) | 11/11 (100%) | 4/4 (100%) | 3/5 (60%) |
| Qwen3.8-27B-FP8 | mt-expanded | 6/6 (100%) | 9/11 (82%) | 6/8 (75%) | 10/11 (91%) | 4/4 (100%) | 5/5 (100%) |
| gemma-4-12B-it-qat-w4a16-ct | single-named | 14/14 (100%) | 28/33 (85%) | 6/25 (24%) | 4/34 (12%) | 2/13 (15%) | 3/16 (19%) |
| gemma-4-12B-it-qat-w4a16-ct | single-expanded | 14/14 (100%) | 31/33 (94%) | 17/25 (68%) | 16/34 (47%) | 9/13 (69%) | 4/16 (25%) |
| gemma-4-12B-it-qat-w4a16-ct | mt-named | 14/14 (100%) | 27/33 (82%) | 15/25 (60%) | 30/34 (88%) | 8/13 (62%) | 11/16 (69%) |
| gemma-4-12B-it-qat-w4a16-ct | mt-expanded | 14/14 (100%) | 31/33 (94%) | 21/25 (84%) | 28/34 (82%) | 9/13 (69%) | 13/16 (81%) |
| gemma-4-31B-it | single-named | 12/12 (100%) | 21/22 (95%) | 12/16 (75%) | 14/22 (64%) | 4/8 (50%) | 3/10 (30%) |
| gemma-4-31B-it | single-expanded | 12/12 (100%) | 21/22 (95%) | 13/16 (81%) | 21/22 (95%) | 4/8 (50%) | 5/10 (50%) |
| gemma-4-31B-it | mt-named | 12/12 (100%) | 20/22 (91%) | 12/16 (75%) | 20/22 (91%) | 7/8 (88%) | 9/10 (90%) |
| gemma-4-31B-it | mt-expanded | 12/12 (100%) | 20/22 (91%) | 14/16 (88%) | 20/22 (91%) | 6/8 (75%) | 8/10 (80%) |

### Error types of wrong answers

- Apertus-v1.5-70B / single (115 wrong): wrong value 85, close (1-10% off) 22, sign flipped 5, scale x10^1 2, scale x10^4 1
- Apertus-v1.5-70B / mt (93 wrong): wrong value 54, close (1-10% off) 32, sign flipped 6, scale x10^1 1
- Qwen3.5-4B / single (133 wrong): wrong value 100, close (1-10% off) 28, scale x10^-1 2, sign flipped 2, no number 1
- Qwen3.5-4B / mt (69 wrong): wrong value 48, close (1-10% off) 20, sign flipped 1
- Qwen3.5-9B / single (154 wrong): wrong value 132, close (1-10% off) 20, sign flipped 2
- Qwen3.5-9B / mt (79 wrong): wrong value 47, close (1-10% off) 29, sign flipped 3
- Qwen3.8-27B-FP8 / single (18 wrong): close (1-10% off) 9, wrong value 8, sign flipped 1
- Qwen3.8-27B-FP8 / mt (14 wrong): wrong value 8, close (1-10% off) 5, sign flipped 1
- gemma-4-12B-it-qat-w4a16-ct / single (122 wrong): wrong value 97, close (1-10% off) 22, scale x10^1 3
- gemma-4-12B-it-qat-w4a16-ct / mt (49 wrong): wrong value 27, close (1-10% off) 20, scale x10^1 2
- gemma-4-31B-it / single (38 wrong): wrong value 19, close (1-10% off) 18, sign flipped 1
- gemma-4-31B-it / mt (20 wrong): close (1-10% off) 10, wrong value 10

### Multi-turn: where chains first go wrong

- Apertus-v1.5-70B: 75 of 120 chains wrong; first error at 25-50% 19, first 25% 45, last 25% 11; recovered (wrong mid-chain, right at the end): 9
- Qwen3.5-4B: 63 of 188 chains wrong; first error at 25-50% 13, 50-75% 8, first 25% 17, last 25% 25; recovered (wrong mid-chain, right at the end): 20
- Qwen3.5-9B: 63 of 188 chains wrong; first error at 25-50% 11, 50-75% 3, first 25% 28, last 25% 21; recovered (wrong mid-chain, right at the end): 17
- Qwen3.8-27B-FP8: 10 of 60 chains wrong; first error at 25-50% 1, first 25% 4, last 25% 5; recovered (wrong mid-chain, right at the end): 6
- gemma-4-12B-it-qat-w4a16-ct: 44 of 188 chains wrong; first error at 25-50% 8, 50-75% 4, first 25% 11, last 25% 21; recovered (wrong mid-chain, right at the end): 12
- gemma-4-31B-it: 18 of 120 chains wrong; first error at 25-50% 1, 50-75% 3, first 25% 3, last 25% 11; recovered (wrong mid-chain, right at the end): 6

### Counterfactual: answers that match the REAL company's value (memory instead of the sheet)

- Apertus-v1.5-70B / single: 1 of 59 wrong answers equal the real-data answer
- Apertus-v1.5-70B / mt: 1 of 41 wrong answers equal the real-data answer
- Qwen3.5-4B / single: 1 of 47 wrong answers equal the real-data answer
- Qwen3.5-4B / mt: 0 of 23 wrong answers equal the real-data answer
- Qwen3.5-9B / single: 0 of 51 wrong answers equal the real-data answer
- Qwen3.5-9B / mt: 0 of 26 wrong answers equal the real-data answer
- Qwen3.8-27B-FP8 / single: 2 of 18 wrong answers equal the real-data answer
- Qwen3.8-27B-FP8 / mt: 0 of 14 wrong answers equal the real-data answer
- gemma-4-12B-it-qat-w4a16-ct / single: 0 of 40 wrong answers equal the real-data answer
- gemma-4-12B-it-qat-w4a16-ct / mt: 0 of 16 wrong answers equal the real-data answer
- gemma-4-31B-it / single: 0 of 16 wrong answers equal the real-data answer
- gemma-4-31B-it / mt: 0 of 14 wrong answers equal the real-data answer

## Random-tree questions (`output_llm/full_random/`)

Local models only (Qwen3.5-4B, Qwen3.5-9B, gemma-4-12B), all three datasets. `pattern` is the root operation of the
tree (`derived` = the whole question is one named concept such as gross profit).

### Accuracy (final answer within 1%)

| model | dataset | single-random | mt-random |
|---|---|---|---|
| Qwen3.5-4B | real | 66/90 (73%) | 73/90 (81%) |
| Qwen3.5-4B | counterfactual | 64/90 (71%) | 69/90 (77%) |
| Qwen3.5-4B | synthetic | 59/90 (66%) | 70/90 (78%) |
| Qwen3.5-9B | real | 56/90 (62%) | 69/90 (77%) |
| Qwen3.5-9B | counterfactual | 54/90 (60%) | 64/90 (71%) |
| Qwen3.5-9B | synthetic | 54/90 (60%) | 72/90 (80%) |
| gemma-4-12B-it-qat-w4a16-ct | real | 60/90 (67%) | 75/90 (83%) |
| gemma-4-12B-it-qat-w4a16-ct | counterfactual | 66/90 (73%) | 67/90 (74%) |
| gemma-4-12B-it-qat-w4a16-ct | synthetic | 64/90 (71%) | 72/90 (80%) |

### Accuracy by question pattern (all datasets, both styles)

| model | condition | derived | diff | growth | max | min | mul | ratio | sum |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | single | 48/51 (94%) | 12/15 (80%) | 14/44 (32%) | 31/31 (100%) | 14/16 (88%) | 12/39 (31%) | 47/57 (82%) | 11/17 (65%) |
| Qwen3.5-4B | mt | 49/51 (96%) | 13/15 (87%) | 8/44 (18%) | 30/31 (97%) | 16/16 (100%) | 27/39 (69%) | 53/57 (93%) | 16/17 (94%) |
| Qwen3.5-9B | single | 33/51 (65%) | 7/15 (47%) | 21/44 (48%) | 27/31 (87%) | 15/16 (94%) | 10/39 (26%) | 42/57 (74%) | 9/17 (53%) |
| Qwen3.5-9B | mt | 47/51 (92%) | 13/15 (87%) | 13/44 (30%) | 31/31 (100%) | 15/16 (94%) | 27/39 (69%) | 45/57 (79%) | 14/17 (82%) |
| gemma-4-12B-it-qat-w4a16-ct | single | 50/51 (98%) | 11/15 (73%) | 11/44 (25%) | 31/31 (100%) | 16/16 (100%) | 8/39 (21%) | 51/57 (89%) | 12/17 (71%) |
| gemma-4-12B-it-qat-w4a16-ct | mt | 48/51 (94%) | 13/15 (87%) | 19/44 (43%) | 31/31 (100%) | 16/16 (100%) | 20/39 (51%) | 52/57 (91%) | 15/17 (88%) |

### Accuracy by expression depth (all datasets)

Depth of the bound expression tree, named concepts counted expanded. Multi-turn rows use the depth of the original question, not the number of turns.

| model | condition | depth 0-1 | depth 2-3 | depth 4-5 | depth 6-7 |
|---|---|---|---|---|---|
| Qwen3.5-4B | single-random | 69/92 (75%) | 62/85 (73%) | 49/77 (64%) | 9/16 (56%) |
| Qwen3.5-4B | mt-random | 63/92 (68%) | 75/85 (88%) | 63/77 (82%) | 11/16 (69%) |
| Qwen3.5-9B | single-random | 55/92 (60%) | 60/85 (71%) | 43/77 (56%) | 6/16 (38%) |
| Qwen3.5-9B | mt-random | 70/92 (76%) | 69/85 (81%) | 53/77 (69%) | 13/16 (81%) |
| gemma-4-12B-it-qat-w4a16-ct | single-random | 60/92 (65%) | 67/85 (79%) | 50/77 (65%) | 13/16 (81%) |
| gemma-4-12B-it-qat-w4a16-ct | mt-random | 67/92 (73%) | 71/85 (84%) | 60/77 (78%) | 16/16 (100%) |

### Error types of wrong answers

- Qwen3.5-4B / single (81 wrong): wrong value 47, scale x10^2 22, close (1-10% off) 11, sign flipped 1
- Qwen3.5-4B / mt (58 wrong): scale x10^2 29, wrong value 26, sign flipped 1, close (1-10% off) 1, scale x10^1 1
- Qwen3.5-9B / single (106 wrong): wrong value 84, scale x10^2 12, close (1-10% off) 9, sign flipped 1
- Qwen3.5-9B / mt (65 wrong): wrong value 32, scale x10^2 16, close (1-10% off) 11, sign flipped 3, no number 1, scale x10^3 1, scale x10^-1 1
- gemma-4-12B-it-qat-w4a16-ct / single (80 wrong): wrong value 46, scale x10^2 24, close (1-10% off) 6, sign flipped 2, scale x10^1 1, scale x10^-1 1
- gemma-4-12B-it-qat-w4a16-ct / mt (56 wrong): wrong value 30, scale x10^2 15, sign flipped 6, close (1-10% off) 5

### Multi-turn: where chains first go wrong

- Qwen3.5-4B: 27 of 157 chains wrong; first error at 25-50% 5, 50-75% 5, first 25% 1, last 25% 16; recovered (wrong mid-chain, right at the end): 17
- Qwen3.5-9B: 39 of 157 chains wrong; first error at 25-50% 9, 50-75% 3, first 25% 6, last 25% 21; recovered (wrong mid-chain, right at the end): 14
- gemma-4-12B-it-qat-w4a16-ct: 28 of 157 chains wrong; first error at 25-50% 9, 50-75% 5, first 25% 1, last 25% 13; recovered (wrong mid-chain, right at the end): 3

### Counterfactual: answers that match the REAL company's value (memory instead of the sheet)

- Qwen3.5-4B / single: 0 of 26 wrong answers equal the real-data answer
- Qwen3.5-4B / mt: 0 of 21 wrong answers equal the real-data answer
- Qwen3.5-9B / single: 1 of 36 wrong answers equal the real-data answer
- Qwen3.5-9B / mt: 0 of 26 wrong answers equal the real-data answer
- gemma-4-12B-it-qat-w4a16-ct / single: 0 of 24 wrong answers equal the real-data answer
- gemma-4-12B-it-qat-w4a16-ct / mt: 1 of 23 wrong answers equal the real-data answer
