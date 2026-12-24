"""Split the Python code of a repo into chunks and store them in ChromaDB.

How to run:
    uv run index.py
    uv run index.py https://github.com/owner/repo
    uv run index.py https://github.com/owner/repo --folder src/package
"""

import argparse
import ast
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import chromadb
import ollama

from config import COLLECTION, DATABASE, EMBED_MODEL, FOLDER, MAX_CHUNKS, MAX_LINES, REPO
from logger import logger
from repo import RepoError, clone_repo, find_folder, get_collection_name, get_commit, parse_url

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SKIP_FOLDERS = {
    "test",
    "tests",
    ".venv",
    "venv",
    "env",
    "site-packages",
    "node_modules",
    "build",
    "dist",
    ".git",
    ".tox",
    ".nox",
    ".eggs",
    "__pycache__",
}


def find_files(folder: Path) -> list[Path]:
    """Find the Python files in a folder and its subfolders, without tests, environments, build folders and symlinks.

    Args:
        folder: The folder to search.

    Returns:
        The files, sorted by path.

    Raises:
        None.
    """
    files = []
    for file in folder.rglob("*.py"):
        parts = file.relative_to(folder).parts[:-1]
        is_test = file.name.startswith("test_") or file.name.endswith("_test.py") or file.name == "conftest.py"
        is_skipped = is_test or any(part.lower() in SKIP_FOLDERS for part in parts)
        if file.is_file() and not file.is_symlink() and not is_skipped:
            files.append(file)
    return sorted(files)


def first_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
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
        if isinstance(node, FUNCTIONS):
            yield node.name, first_line(node), node.end_lineno
        elif isinstance(node, ast.ClassDef):
            methods = [m for m in node.body if isinstance(m, FUNCTIONS)]
            end = first_line(methods[0]) - 1 if methods else node.end_lineno
            yield node.name, first_line(node), end  # class header and docstring
            for m in methods:
                yield f"{node.name}.{m.name}", first_line(m), m.end_lineno


def read_chunks(root: Path, file: Path) -> list[dict[str, Any]]:
    """Read one file as text and split it into chunks. The code is never run.

    Args:
        root: The folder of the repo.
        file: The Python file.

    Returns:
        The chunks, each with an id, document, metadata and the text to turn into a vector.

    Raises:
        SyntaxError: If the file is not valid Python 3.
        ValueError: If the file is not normal text.
        RecursionError: If the code is nested too deeply.
        MemoryError: If the code is too complex.
        OSError: If the file cannot be opened.
    """
    code = file.read_text(encoding="utf-8-sig")
    lines = code.split("\n")  # like Python itself counts lines; splitlines() also splits on rare characters
    path = file.relative_to(root).as_posix()
    logger.debug("Reading %s", path)

    chunks = []
    for name, first, last in find_chunks(ast.parse(code)):
        for start in range(first, last + 1, MAX_LINES):
            end = min(start + MAX_LINES - 1, last)
            chunk = lines[start - 1 : end]
            chunks.append(
                {
                    "id": f"{path}:{start}-{end}",
                    # Include line numbers so the model can refer to them
                    "document": "\n".join(f"{start + i}: {line}" for i, line in enumerate(chunk)),
                    "metadata": {"path": path, "name": name, "start": start, "end": end},
                    "text": f"{path} {name}\n" + "\n".join(chunk),
                }
            )
    return chunks


def read_folder(root: Path, folder: str) -> list[dict[str, Any]]:
    """Split all Python files in a folder into chunks and show how many there are.

    Args:
        root: The folder of the repo.
        folder: The folder inside the repo to read.

    Returns:
        The chunks of all files.

    Raises:
        None.
    """
    files = find_files(root / folder)
    chunks = []
    skipped = 0
    for file in files:
        try:
            chunks += read_chunks(root, file)
        except (SyntaxError, ValueError, RecursionError, MemoryError, OSError) as error:
            skipped += 1
            logger.debug("Skipped %s: %s", file, error)
    logger.info("Found %d files and %d chunks", len(files) - skipped, len(chunks))
    if skipped:
        logger.info("Skipped %d files that could not be parsed. See logs.log for their names.", skipped)
    return chunks


def confirm(chunk_count: int) -> bool:
    """Ask whether to continue if there are many chunks, because that can take hours.

    Args:
        chunk_count: The number of chunks.

    Returns:
        True if the number is small enough or the user agrees.

    Raises:
        None.
    """
    if chunk_count <= MAX_CHUNKS:
        return True
    try:
        return input(f"{chunk_count} chunks can take a long time. Continue? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def store_chunks(name: str, metadata: dict[str, str], chunks: list[dict[str, Any]]) -> None:
    """Turn the chunks into vectors and store them. This replaces only the collection with this name.

    Args:
        name: The name of the Chroma collection.
        metadata: What to remember about the collection, such as the owner, repo, folder and commit.
        chunks: The chunks to store.

    Returns:
        None.

    Raises:
        ollama.ResponseError: If the model is not installed.
        ConnectionError: If Ollama is not running.
    """
    embeddings = []
    for number, chunk in enumerate(chunks, start=1):
        embeddings.append(ollama.embed(model=EMBED_MODEL, input=chunk["text"])["embeddings"][0])
        logger.debug("Chunk %d: %s (%s)", number, chunk["id"], chunk["metadata"]["name"])
        if number % 100 == 0:
            logger.info("%d of %d chunks processed", number, len(chunks))

    # The old collection is only deleted after all vectors are ready, so a failed run does not lose it
    db = chromadb.PersistentClient(path=DATABASE)
    if name in [c.name for c in db.list_collections()]:
        db.delete_collection(name)
    collection = db.create_collection(name, metadata={"hnsw:space": "cosine"} | metadata)
    size = db.get_max_batch_size()  # Chroma refuses more chunks than this at once
    for i in range(0, len(chunks), size):
        batch = chunks[i : i + size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["document"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
            embeddings=embeddings[i : i + size],
        )
    logger.info("Done: %d chunks stored in %s/", len(chunks), DATABASE)


def main() -> None:
    """Read the command line and index scikit-learn or another repo.

    Args:
        None.

    Returns:
        None.

    Raises:
        SystemExit: If the command line arguments are invalid or there is nothing to index.
        ollama.ResponseError: If the model is not installed.
        ConnectionError: If Ollama is not running.
    """
    parser = argparse.ArgumentParser(description="Index the Python code of a repo.")
    parser.add_argument("url", nargs="?", help="a public GitHub repo (default: the scikit-learn code of the test set)")
    parser.add_argument("--folder", help="only index this folder of the repo")
    args = parser.parse_args()
    if args.folder and not args.url:
        parser.error("--folder only works together with a URL")

    root, folder, name, metadata = REPO, FOLDER, COLLECTION, {}
    if args.url:
        try:
            owner, repo = parse_url(args.url)
            root = clone_repo(owner, repo)
            folder = find_folder(root, args.folder or ".")
            metadata = {"owner": owner, "repo": repo, "folder": folder, "commit": get_commit(root)}
        except RepoError as error:
            logger.error("%s", error)
            raise SystemExit(1) from None
        name = get_collection_name(owner, repo, folder)

    logger.info("Indexing %s with %s", root / folder, EMBED_MODEL)
    chunks = read_folder(root, folder)
    if not chunks:
        logger.error("No Python functions or classes found in %s", root / folder)
        raise SystemExit(1)
    if not confirm(len(chunks)):
        logger.info("Stopped. Use --folder to index a smaller part.")
        raise SystemExit(1)
    store_chunks(name, metadata, chunks)


if __name__ == "__main__":
    main()
