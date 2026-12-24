"""Settings shared by all scripts.

How to use (this file is not run by itself):
    from config import TOP_K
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
TOP_K = 10  # chunks per question
MAX_LINES = 60  # longer pieces of code are split up; after changing this, run index.py again

# Source code
REPO = Path("scikit-learn")
FOLDER = "sklearn/tree"  # only this folder is read
COMMIT = "f8b5af7c3b8b4187b2f27417239a2cfda7e332d9"  # the test questions depend on its line numbers

# Other repos
REPOS = Path("repos")  # downloaded repos
MAX_CHUNKS = 2000  # above this number, index.py asks for confirmation first

# Storage
DATABASE = "database"
COLLECTION = "code"
PROMPTS = Path("prompts")
RESULTS = Path("results")
