# ask-repo-rag

Ask a question about scikit-learn's decision tree code and get an answer with links to the exact source lines. It also
works for [other public Python repos](#use-another-repo).

It is a small RAG app that runs locally with Ollama and ChromaDB, without paid APIs or LangChain.

> This is an unofficial project. It is not affiliated with or endorsed by scikit-learn.

## Example

```text
$ uv run ask.py "When does the tree skip pruning?"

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

git clone --filter=blob:none --no-checkout https://github.com/scikit-learn/scikit-learn.git
git -C scikit-learn sparse-checkout set sklearn/tree
git -C scikit-learn checkout f8b5af7c3b8b4187b2f27417239a2cfda7e332d9

uv run index.py
```

The scikit-learn commit is fixed, because the test set depends on its line numbers.

## Usage

| What | Command |
|---|---|
| Open the web app | `uv run uvicorn web:app` |
| Chat with the bot | `uv run chat.py` |
| Ask one question | `uv run ask.py "your question"` |
| Test a prompt version | `uv run evaluate.py --prompt v5` |
| Test with another number of chunks | `uv run evaluate.py --prompt v5 --chunks 5` |
| Add up the scores | `uv run scores.py` |

To add a prompt version, create a file such as `prompts/v6.txt`. `{question}` and `{code}` are filled in automatically.
After a test, fill in the empty scores in the new file in `results/`. `logs.log` shows every step, including the full
prompts.

The settings, such as the models and the number of chunks, are in [config.py](config.py).

### Web app

After setup and indexing, run `uv run uvicorn web:app` and open <http://127.0.0.1:8000>. Select an indexed
repository and ask a question; answers stream as they are generated and include links to the retrieved source lines.
To add another repository or folder, index it using the commands below, then refresh the page.

The web app is intended for local use: it has no authentication. Do not expose it to an untrusted network.
Ollama must be running with both configured models installed. Each question is answered independently.

## Use another repo

```text
uv run index.py https://github.com/owner/repo
uv run ask.py --repo owner/repo "your question"
uv run chat.py --repo owner/repo
```

- **Large repos:** add `--folder src/package` to `index.py` to index only one folder. Above 2,000 chunks it asks for
  confirmation first, because that can take a long time.
- **Several folders:** if you indexed more than one folder of a repo, choose one with `--folder` in `ask.py` or `chat.py`.
- **Newer code:** a downloaded repo is reused. Delete its folder in `repos/` and index it again to get the newest version.
- **Safety:** the code of a repo is only read as text. It is never run, imported or installed.

What to expect:

- **The scores do not apply.** Everything in [RESULTS.md](RESULTS.md) was measured only on the scikit-learn test set.
  How good the answers are for other repos has not been measured.
- **Only public Python repos on GitHub are supported.** Private repos and other languages are not.
- **Not everything is indexed.** Tests, build folders and code outside functions and classes are skipped.
- **Use prompt v5, the default.** v3 and v4 mention scikit-learn by name, because they were written for the test set.

## How it works

1. **[index.py](index.py)** splits the Python files in `sklearn/tree`, or in another repo, into chunks of at most 60 lines, turns each chunk
   into a vector with `bge-m3` and stores it in ChromaDB.
2. **[ask.py](ask.py)** finds the 10 chunks that best match the question and lets `qwen3.5:4b` answer with them.
3. **[evaluate.py](evaluate.py)** asks all [test questions](tests/questions.json) with one prompt version. Every version
   gets the same chunks, so only the prompt differs.

## Limitations

- **Python only:** the algorithm that finds the best split is written in Cython, which is not indexed.
- **One fixed version:** answers describe the commit above, not the latest scikit-learn.
- **Answers can be wrong:** check the linked lines, because the model sometimes cites the wrong ones.
- **Slow without a GPU:** an answer took about 1 to 2 minutes on my CPU.

## Credits

The indexed code is from [scikit-learn](https://github.com/scikit-learn/scikit-learn) (BSD 3-Clause license). It is
downloaded during setup and is not part of this repository.
