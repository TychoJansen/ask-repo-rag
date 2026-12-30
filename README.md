# ask-repo-rag

Ask a question about scikit-learn's decision tree code and get an answer with links to the exact source lines. It also
works for [other public Python repos](#use-another-repo).

It is a small RAG app that runs locally with Ollama and ChromaDB, without paid APIs or LangChain.

> This is an unofficial project. It is not affiliated with or endorsed by scikit-learn.

## Example

```text
$ uv run -m ask_repo.ask "When does the tree skip pruning?"

RETRIEVED CODE
- BaseDecisionTree._prune_tree: https://github.com/scikit-learn/scikit-learn/blob/f8b5af7c3b8b4187b2f27417239a2cfda7e332d9/sklearn/tree/_classes.py#L588-L616
...

ANSWER
The tree skips pruning when `ccp_alpha` is set to 0.0.

592:         if self.ccp_alpha == 0.0:
593:             return
...
```

This output is shortened.

## Setup

You need [Git](https://git-scm.com), [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```text
git clone https://github.com/TychoJansen/ask-repo-rag.git
cd ask-repo-rag
uv sync

ollama pull qwen3.5:4b
ollama pull bge-m3

uv run -m ask_repo.index https://github.com/scikit-learn/scikit-learn --folder sklearn/tree --commit f8b5af7c3b8b4187b2f27417239a2cfda7e332d9
```

The scikit-learn commit is fixed, because the test set depends on its line numbers. Everything that is created while
running, such as the database, the downloaded repos and `logs.log`, is stored in `data/`.

## Usage

| What | Command |
|---|---|
| Open the web app | `uv run uvicorn ask_repo.web:app` |
| Chat with the bot | `uv run -m ask_repo.chat` |
| Ask one question | `uv run -m ask_repo.ask "your question"` |
| Test a prompt version | `uv run eval/evaluate.py --prompt v5` |
| Test with another number of chunks | `uv run eval/evaluate.py --prompt v5 --chunks 5` |
| Test with hybrid search | `uv run eval/evaluate.py --prompt v5 --search hybrid` |
| Only measure the search | `uv run eval/evaluate.py --retrieval-only --search hybrid` |
| Test with a reranker | `uv run eval/evaluate.py --prompt v5 --reranker gte` |
| Test without repeated chunks | `uv run eval/evaluate.py --prompt v5 --chunks 5 --unique` |
| Add up the scores | `uv run eval/scores.py` |
| Run the unit tests | `uv run pytest` |

To add a prompt version, create a file such as `src/ask_repo/prompts/v6.txt`. `{question}` and `{code}` are filled in
automatically. After a test, fill in the empty scores in the new file in `eval/results/`. `data/logs.log` shows every
step of the last run, including the full prompts. It is replaced every time you run a command.

The settings, such as the models, the default repo and the number of chunks, are in
[config.py](src/ask_repo/config.py).

### Hybrid search

Add `--search hybrid` to `ask`, `chat` or `evaluate.py`, or choose it in the web app. By default, only the embedding
search is used, which compares the meaning of the question and the code. Hybrid search is an experiment that adds
[BM25](https://en.wikipedia.org/wiki/Okapi_BM25), which looks for the same words:

1. Both searches find 20 chunks. BM25 splits names, so "max features" also matches `max_features` and `maxFeatures`.
2. The two lists are merged with Reciprocal Rank Fusion: a chunk gets `1 / (60 + place)` points for each list it is in.
3. The 10 chunks with the most points are used, or the best 20 go to the reranker.

It uses the existing index, so you do not have to index again.

### Reranker

Add `--reranker gte` or `--reranker minilm` to `ask`, `chat` or `evaluate.py`, or choose one in the web app. The first
search then finds 20 chunks, and the reranker reads each one together with the question and keeps the best 5. It is off by
default.

| Name | Model | Good to know |
|---|---|---|
| `gte` | [gte-reranker-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base) | Reads whole chunks. Downloads about 600 MB the first time |
| `minilm` | [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | Much faster, but cuts off chunks after 512 tokens. Downloads about 90 MB |

### Web app

After setup and indexing, run `uv run uvicorn ask_repo.web:app` and open <http://127.0.0.1:8000>. Select an indexed
repository and ask a question; answers stream as they are generated and include links to the retrieved source lines.
To add another repository or folder, index it using the commands below, then refresh the page.

The web app is intended for local use: it has no authentication. Do not expose it to an untrusted network.
Ollama must be running with both configured models installed. Each question is answered independently.

## Use another repo

```text
uv run -m ask_repo.index https://github.com/owner/repo
uv run -m ask_repo.ask --repo owner/repo "your question"
uv run -m ask_repo.chat --repo owner/repo
```

- **Large repos:** add `--folder src/package` to `index` to index only one folder. Above 2,000 chunks it asks for
  confirmation first, because that can take a long time.
- **Several folders:** if you indexed more than one folder of a repo, choose one with `--folder` in `ask` or `chat`.
- **Fixed version:** add `--commit <full hash>` to `index` to index an exact commit.
- **Newer code:** a downloaded repo is reused. Delete its folder in `data/repos/` and index it again to get the newest version.
- **Safety:** the code of a repo is only read as text. It is never run, imported or installed.

What to expect:

- **The scores do not apply.** Everything in [RESULTS.md](eval/RESULTS.md) was measured only on the scikit-learn test set.
  How good the answers are for other repos has not been measured.
- **Only public Python repos on GitHub are supported.** Private repos and other languages are not.
- **Not everything is indexed.** Tests, build folders and code outside functions and classes are skipped.
- **Use prompt v5, the default.** v3 and v4 mention scikit-learn by name, because they were written for the test set.

## How it works

1. **[index.py](src/ask_repo/index.py)** splits the Python files in `sklearn/tree`, or in another repo, into chunks of at most 60 lines, turns each chunk
   into a vector with `bge-m3` and stores it in ChromaDB.
2. **[search.py](src/ask_repo/search.py)** finds the 10 chunks that best match the question. With `--search hybrid`,
   it also looks for the same words. With `--reranker`, it chooses the best 5 out of 20 instead.
3. **[answer.py](src/ask_repo/answer.py)** lets `qwen3.5:4b` answer with them.
4. **[evaluate.py](eval/evaluate.py)** asks all [test questions](eval/questions.json) with one prompt version. Every version
   gets the same chunks, so only the prompt differs.

## Limitations

- **Python only:** the algorithm that finds the best split is written in Cython, which is not indexed.
- **One fixed version:** answers describe the commit above, not the latest scikit-learn.
- **Answers can be wrong:** check the linked lines, because the model sometimes cites the wrong ones.
- **Slow without a GPU:** an answer took about 1 to 2 minutes on my CPU.

## Credits

The indexed code is from [scikit-learn](https://github.com/scikit-learn/scikit-learn) (BSD 3-Clause license). It is
downloaded to `data/repos/` during setup and is not part of this repository.
