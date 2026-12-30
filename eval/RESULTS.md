# Results

**Best setup tested: prompt v4 or v5 with 10 chunks.** Both answered all 8 answerable questions correctly and refused all 4 unanswerable
ones. 7 of 8 answerable questions had correct citations.

## Purpose of each prompt

- **v1, baseline:** shows what the model does with no guidance, so there is something to compare against.
- **v2, citations:** makes every claim checkable by tying it to a file and line numbers.
- **v3, grounding and refusal:** stops the model from guessing or using what it remembers about scikit-learn, and gives it a
  way to say the answer is missing.
- **v4, quote first:** makes the model copy its evidence before it answers, so the answer is based on real lines of code.
- **v5, any repo:** v4 without the name scikit-learn, so it can be used for every repo.

v2 and v3 each add one idea to v1. v4 adds one idea to v3. v5 changes one phrase in v4.

## Test 1: v1, v2 and v3 with 5 chunks

All three prompts got the same 5 chunks of code per question. To repeat this, add `--chunks 5` to the test command.

| Prompt | Correct | Correct citations | Refused | Supported | Cited lines were retrieved |
|---|---|---|---|---|---|
| [v1](../src/ask_repo/prompts/v1.txt) | 8 of 8 | 4 of 8 | 3 of 4 | 6 of 12 | 8 of 8 |
| [v2](../src/ask_repo/prompts/v2.txt) | 7 of 8 | 5 of 8 | 3 of 4 | 8 of 12 | 9 of 11 |
| [v3](../src/ask_repo/prompts/v3.txt) | 7 of 8 | 5 of 8 | 4 of 4 | 8 of 12 | 8 of 9 |

## Test 2: 5 or 10 chunks

Both runs use prompt v3.

| | 5 chunks | 10 chunks |
|---|---|---|
| Average recall | 0.51 | 0.80 |
| Expected lines found | 5 of 8 | 7 of 8 |
| Correct | 7 of 8 | 8 of 8 |
| Correct citations | 5 of 8 | 6 of 8 |
| Refused | 4 of 4 | 4 of 4 |
| Supported | 8 of 12 | 7 of 12 |
| Time for 12 questions | about 11 min | about 20 min |

## Test 3: v3, v4 and v5 with 10 chunks

All three prompts got the same 10 chunks of code per question.

| Prompt | Correct | Correct citations | Refused | Supported | Cited lines were retrieved |
|---|---|---|---|---|---|
| [v3](../src/ask_repo/prompts/v3.txt) | 8 of 8 | 6 of 8 | 4 of 4 | 7 of 12 | 6 of 8 |
| [v4](../src/ask_repo/prompts/v4.txt) | 8 of 8 | 7 of 8 | 4 of 4 | 9 of 12 | 9 of 9 |
| [v5](../src/ask_repo/prompts/v5.txt) | 8 of 8 | 7 of 8 | 4 of 4 | 9 of 12 | 9 of 10 |

## Test 4: embeddings or hybrid search

[Hybrid search](../README.md#hybrid-search) adds BM25, which looks for the same words, to the embedding search. Its
settings were chosen before measuring and not changed afterwards. To repeat this, run
`uv run eval/evaluate.py --retrieval-only --search hybrid`, with `--chunks 5` or `--reranker gte` for the other rows.

| | Embeddings | Hybrid |
|---|---|---|
| Average recall, 5 chunks | 0.51 | 0.51 |
| Average recall, 10 chunks | 0.80 | 0.93 |
| Average recall, best 5 of 20 with reranker `gte` | 0.58 | 0.61 |
| Expected lines found, 5 chunks | 5 of 8 | 5 of 8 |
| Expected lines found, 10 chunks | 7 of 8 | 8 of 8 |
| Expected lines found, best 5 of 20 with reranker `gte` | 6 of 8 | 5 of 8 |

Only 3 of the 8 answerable questions got a different recall, shown as embeddings → hybrid:

| Question | 5 chunks | 10 chunks | `gte` |
|---|---|---|---|
| How can I print my tree as text? | 0.09 → 0.41 | 0.41 → 0.74 | 0.33 → 0.91 |
| Why is my tree so big? | 0.00 → 0.67 | 0.00 → 0.67 | 0.33 → 0.00 |
| Which columns matter most? | 1.00 → 0.00 | 1.00 → 1.00 | 0.00 → 0.00 |

- **Print as text is a real gain.** "print" and "text" are rare words in this code, and BM25 found parts of `export_text`
  that the embedding search did not have in its top 20.
- **Tree so big is mostly luck.** "tree" is in all 110 chunks, so it says nothing about the topic. BM25 chose `_prune_tree`
  because it is short and contains "tree" 17 times.
- **Columns shows the weak side.** The code says "features" and not "columns", so BM25 did not find it. That moved the right
  chunk from place 3 to place 9.

The answers were compared with prompt v5 and 10 chunks. On average, 8 of the 10 chunks per question were the same.

| | Embeddings | Hybrid |
|---|---|---|
| Correct | 8 of 8 | not scored yet |
| Correct citations | 7 of 8 | not scored yet |
| Refused | 4 of 4 | not scored yet |
| Supported | 9 of 12 | not scored yet |
| Cited lines were retrieved | 9 of 10 | 8 of 9 |

- **Print as text:** with hybrid, the answer quotes the documentation of `export_text` with a usage example. With embeddings,
  it quotes the last lines of the function itself.
- **Tree so big:** both answers quote the same note about default values. Hybrid did not use `_prune_tree`, so the higher
  recall made no difference here.
- **Cited lines:** the one miss in both runs is a false alarm. The check reads "L2" in "minimizes the L2" as line 2.

## Findings

1. **More chunks clearly improved the search.** Average recall went from 0.51 to 0.80. Correctness and citations each improved
   by one question, at the cost of about twice the time.
2. **Asking for citations gives more citations, not better ones.** With v2, 11 of 12 answers cited lines, against 8 of 12 with v1.
   The number of answers with only correct citations stayed at 6.
3. **Telling the model to use only the given code seems to help it refuse.** v3 refused all 4 unanswerable questions, v1 and
   v2 refused 3.
4. **That instruction needs a good search.** With 5 chunks, v3 explained `export_text` incorrectly, because the search had
   found only the end of that function. With 10 chunks, the answer was correct.
5. **Copying the evidence first gave the best scores so far.** With v4, supported answers went from 7 to 9 of 12, and correct
   citations from 6 to 7 of 8. All 28 lines that it copied with a line number were exact.
6. **Unsupported claims are still the weakest point.** When code is missing, v4 says so, but in 2 of the 4 unanswerable
   questions it still guesses which file it is in.
7. **The general prompt works as well as the scikit-learn one.** v4 and v5 have the same scores. v5 did copy 10 of its 73
   lines with the wrong line number, all in one answer.
8. **Hybrid search only clearly raised recall with 10 chunks.** It went from 0.80 to 0.93, but two thirds of that comes from
   one lucky question. With 5 chunks it stayed at 0.51, and with `gte` it went from 0.58 to 0.61.

## Prompt log

| Version | What changed | Why | What happened |
|---|---|---|---|
| v1 | Nothing: this is the starting point | To have something to compare with | Correct answers, but often without correct citations |
| v2 | v1 plus: cite the file and lines for every claim | v1 had correct citations for only 4 of 8 questions. Expected: about 6 | 5 of 8. One answer contradicts itself |
| v3 | v1 plus: use only this code and say what is missing | v1 made claims that were not in the code. Expected: about 9 of 12 supported | 8 of 12 supported and 4 of 4 refused. One answer became wrong |
| v4 | v3 plus: first copy at most 10 lines that answer the question | v3 still made claims that were not in the code. Expected: about 9 of 12 supported | 9 of 12 supported and 7 of 8 with correct citations. Once it copied 15 lines instead of 10 |
| v5 | v4 with "about scikit-learn" changed to "about this project" | To use the prompt for every repo. Expected: the same scores as v4 | The same scores. All answers are worded differently |

## How it was measured

The [test set](questions.json) has 12 questions: 6 normal, 2 vague and 4 unanswerable. Every prompt version gets the
same saved chunks and the same model settings, with temperature 0.

| Score | Meaning | How |
|---|---|---|
| Recall | Which part of the expected lines was retrieved? | Automatic |
| Cited lines were retrieved | Did the model receive every line it cites? Counts only answers that cite lines | Automatic |
| Correct | Is the question itself answered correctly? Mistakes in side remarks do not count | By reading |
| Correct citations | Do all cited lines support the answer? No citation counts as a miss | By reading |
| Refused | Does the answer clearly say that the code does not contain it? | By reading |
| Supported | Is every claim about the code backed by the retrieved chunks? True but not retrieved counts as unsupported | By reading |

The full answers and scores are in [results/](results/). Only compare prompts that have the same `retrieval_id`.

## Limitations

- **Small test set:** with 12 questions, a difference of one or two answers can be chance.
- **Scores are a judgement:** someone else could score an answer differently.
- **Strict expected lines:** they point to the implementation. A docstring with the same information counts as not found.
- **Other repos were not measured.** All scores are for the scikit-learn test set only.
- **v1 and v2 were not tested with 10 chunks,** and v4 and v5 were not tested with 5. Only compare prompts within one test.
