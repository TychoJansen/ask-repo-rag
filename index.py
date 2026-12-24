"""Split the scikit-learn tree code into chunks and store them in ChromaDB.

How to run:
    uv run index.py
"""

import ast
from collections.abc import Iterator
from typing import Any

import chromadb
import ollama

from config import COLLECTION, DATABASE, EMBED_MODEL, FOLDER, MAX_LINES, REPO
from logger import logger


def first_line(node: ast.FunctionDef | ast.ClassDef) -> int:
    """Find the line where a function or class starts, including decorators such as @property.

    Args:
        node: The function or class.

    Returns:
        The first line number.

    Raises:
        None.
    """
    return min([node.lineno] + [d.lineno for d in node.decorator_list])


def find_chunks(tree: ast.Module) -> Iterator[tuple[str, int, int]]:
    """Find every function, class and method in a file.

    Args:
        tree: The parsed Python file.

    Yields:
        The name, first line and last line. For a class, only the part before its first method.

    Raises:
        None.
    """
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            yield node.name, first_line(node), node.end_lineno
        elif isinstance(node, ast.ClassDef):
            methods = [m for m in node.body if isinstance(m, ast.FunctionDef)]
            end = first_line(methods[0]) - 1 if methods else node.end_lineno
            yield node.name, first_line(node), end  # class header and docstring
            for m in methods:
                yield f"{node.name}.{m.name}", first_line(m), m.end_lineno


ids: list[str] = []
documents: list[str] = []
metadatas: list[dict[str, Any]] = []
embeddings: list[list[float]] = []
logger.info("Indexing %s with %s", REPO / FOLDER, EMBED_MODEL)

for file in sorted((REPO / FOLDER).glob("*.py")):  # no subfolders, so no tests
    code = file.read_text(encoding="utf-8")
    lines = code.splitlines()
    path = file.relative_to(REPO).as_posix()
    logger.info("Reading %s (%d lines)", path, len(lines))

    for name, first, last in find_chunks(ast.parse(code)):
        for start in range(first, last + 1, MAX_LINES):
            end = min(start + MAX_LINES - 1, last)
            chunk = lines[start - 1 : end]
            text = f"{path} {name}\n" + "\n".join(chunk)

            ids.append(f"{path}:{start}-{end}")
            # Include line numbers so the model can refer to them
            documents.append("\n".join(f"{start + i}: {line}" for i, line in enumerate(chunk)))
            metadatas.append({"path": path, "name": name, "start": start, "end": end})
            embeddings.append(ollama.embed(model=EMBED_MODEL, input=text)["embeddings"][0])
            logger.debug("Chunk %d: %s (%s)", len(ids), ids[-1], name)

if not ids:
    logger.error("No code found in %s. Is the repo in this folder?", REPO / FOLDER)
    raise SystemExit(1)

db = chromadb.PersistentClient(path=DATABASE)
if COLLECTION in [c.name for c in db.list_collections()]:
    db.delete_collection(COLLECTION)
db.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"}).add(
    ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings
)
logger.info("Done: %d chunks stored in %s/", len(ids), DATABASE)
