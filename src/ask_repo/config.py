"""Settings shared by all scripts.

How to use (this file is not run by itself):
    from ask_repo.config import TOP_K
"""

from pathlib import Path

# Models
CHAT_MODEL = "qwen3.5:4b"
EMBED_MODEL = "bge-m3"  # after changing this, run index.py again
TEMPERATURE = 0  # 0 makes the answers as repeatable as possible
CONTEXT_SIZE = 16384  # maximum number of tokens for the prompt and answer together

# Prompt
DEFAULT_PROMPT = "v5"  # used if no --prompt is given

# Search
SEARCHES = ("embeddings", "hybrid")
DEFAULT_SEARCH = "embeddings"
TOP_K = 10  # chunks per question
MAX_LINES = 60  # longer pieces of code are split up; after changing this, run index.py again

# Skipping chunks that mostly repeat a better match, only used with --unique
UNIQUE_CANDIDATES = 50  # chunks that the first search passes on, so enough are left after skipping
MAX_REPEATED = 0.5  # skip a chunk if at least this part of its lines was already in the chosen chunks

# Hybrid search, which combines the embedding search with a search for the same words
HYBRID_CANDIDATES = 20  # chunks that each of the two searches finds, or more if more are needed
RRF_K = 60  # a higher number makes the difference between place 1 and place 10 smaller
# Words that say little about the topic: the standard English list of Lucene, plus question words and pronouns
COMMON_WORDS = frozenset(
    """
    a an and are as at be but by for if in into is it no not of on or such that the their then there these they this
    to was will with
    how what when where which who why can did do does i me my we you your
    """.split()
)

# Reranking, only used with --reranker
RERANK_CANDIDATES = 20  # chunks that the first search passes on to the reranker
RERANK_TOP_K = 5  # chunks that are left after reranking
RERANKERS = {
    "gte": {
        "model": "Alibaba-NLP/gte-reranker-modernbert-base",
        "revision": "f7481e6055501a30fb19d090657df9ec1f79ab2c",  # a fixed version, so results can be repeated
        "max_tokens": 8192,
    },
    "minilm": {
        "model": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        "max_tokens": 512,  # longer chunks are cut off
    },
}

# The repo that questions are about if no --repo is given
DEFAULT_REPO = "scikit-learn/scikit-learn"
DEFAULT_FOLDER = "sklearn/tree"

# Indexing
MAX_CHUNKS = 2000  # above this number, index.py asks for confirmation first

# Storage: everything that is created while running is in data/
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DATABASE = DATA / "database"
REPOS = DATA / "repos"  # downloaded repos
LOG_FILE = DATA / "logs.log"
PROMPTS = Path(__file__).resolve().parent / "prompts"
