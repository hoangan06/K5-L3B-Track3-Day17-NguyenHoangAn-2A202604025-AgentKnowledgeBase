# Benchmark results

25 questions · generator = MODEL_STRONG (`openai/gpt-5.4-20260305`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 2.5 / 15 · fast 0.75 / 4.5

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 44% | 0% | 3.19 | 1.0 | 51 / 87 | 0.0014 | 0 |
| flat | 92% | 93% | 2.39 | 1.0 | 999 / 94 | 0.0039 | 0 |
| agentic | 94% | 92% | 4.14 | 2.1 | 1634 / 116 | 0.0039 | 0 |
| wiki | 70% | 98% | 2.45 | 1.0 | 3097 / 88 | 0.0091 | 0 |
| graph | 88% | 93% | 2.20 | 1.0 | 2771 / 84 | 0.0082 | 0 |
| hybrid | 90% | 100% | 2.38 | 1.0 | 2883 / 94 | 0.0086 | 0 |

## Accuracy by question type

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 0% | 75% | 75% | 75% | 75% | 75% |
| conflict (n=1) | 50% | 50% | 50% | 100% | 50% | 50% |
| cross_component (n=3) | 67% | 100% | 100% | 17% | 67% | 100% |
| multi_hop (n=4) | 75% | 100% | 100% | 75% | 88% | 88% |
| single_hop (n=13) | 35% | 92% | 96% | 73% | 96% | 92% |
| unanswerable (n=2) | 50% | 100% | 100% | 100% | 100% | 100% |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| wiki | 132 | 196808 / 68003 | 817.7 | 0.9969 |
| graph | 110 | 138321 / 58108 | 599.0 | 1.2174 |

## Per-question scores

| id | type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|---|
| q01 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q02 | single_hop | 0.5 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| q03 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q04 | single_hop | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q05 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q06 | multi_hop | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q07 | aggregation | 0.0 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| q08 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q09 | cross_component | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q10 | cross_component | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q11 | conflict | 0.5 | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 |
| q12 | single_hop | 0.5 | 1.0 | 1.0 | 0.0 | 1.0 | 0.5 |
| q13 | single_hop | 0.0 | 0.5 | 1.0 | 0.5 | 1.0 | 1.0 |
| q14 | cross_component | 1.0 | 1.0 | 1.0 | 0.5 | 0.0 | 1.0 |
| q15 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q16 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q17 | multi_hop | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q18 | multi_hop | 0.5 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| q19 | single_hop | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 | 0.5 |
| q20 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q21 | aggregation | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q22 | single_hop | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q23 | multi_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q24 | unanswerable | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q25 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.
