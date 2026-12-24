"""Download public GitHub repos and find out where their code and index are stored.

How to use (this file is not run by itself):
    from repo import clone_repo
"""

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import chromadb

from config import COLLECTION, COMMIT, DATABASE, FOLDER, REPOS
from logger import logger

GITHUB_URL = re.compile(r"https://github\.com/([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9._-]+?)(?:\.git)?/?")


@dataclass
class Source:
    """The indexed code that questions are about."""

    owner: str
    repo: str
    folder: str
    commit: str
    collection: str


# The fixed code of the test set, used if no other repo is chosen
SCIKIT_LEARN = Source("scikit-learn", "scikit-learn", FOLDER, COMMIT, COLLECTION)


class RepoError(Exception):
    """A problem with a repo that the user can solve, with a clear message."""


def parse_url(url: str) -> tuple[str, str]:
    """Get the owner and repo name from a GitHub URL.

    Args:
        url: The URL, such as "https://github.com/owner/repo".

    Returns:
        The owner and repo in lower case, because GitHub ignores the difference.

    Raises:
        RepoError: If it is not the URL of a GitHub repo.
    """
    match = GITHUB_URL.fullmatch(url)
    if not match or match[2] in (".", "..", ".git"):
        raise RepoError(f"This is not a GitHub repo: {url}\nUse a URL like https://github.com/owner/repo")
    return match[1].lower(), match[2].lower()


def clone_repo(owner: str, repo: str) -> Path:
    """Download the newest version of a repo, or reuse it if it was downloaded before.

    Args:
        owner: The owner of the repo.
        repo: The name of the repo.

    Returns:
        The folder with the downloaded repo.

    Raises:
        RepoError: If the repo is missing or private, or cannot be downloaded.
    """
    target = REPOS / f"{owner}__{repo}"
    if (target / ".git").exists():
        logger.info("Using the copy in %s. Delete that folder to download the newest version.", target)
        return target

    url = f"https://github.com/{owner}/{repo}"
    logger.info("Downloading %s", url)
    REPOS.mkdir(exist_ok=True)
    # Without a login, private repos are never downloaded by accident
    # Without symlinks, no file can point outside the repo
    command = ["git", "-c", "credential.helper=", "clone", "--quiet", "--depth", "1"]
    command += ["-c", "core.symlinks=false", "-c", "core.longpaths=true", "--", url, str(target)]
    no_login = {"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "GIT_LFS_SKIP_SMUDGE": "1", "LC_ALL": "C"}
    try:
        result = subprocess.run(command, env=os.environ | no_login, capture_output=True, text=True, errors="replace")
    except FileNotFoundError:
        raise RepoError("Git is not installed. Download it from https://git-scm.com") from None
    if result.returncode != 0:
        logger.debug("Git said: %s", result.stderr)
        if "not found" in result.stderr or "could not read Username" in result.stderr:
            raise RepoError(f"{url} does not exist or is private. Only public repos are supported.")
        raise RepoError(f"Could not download {url}:\n{result.stderr.strip()}")
    return target


def get_commit(target: Path) -> str:
    """Find out which commit of a repo was downloaded.

    Args:
        target: The folder with the downloaded repo.

    Returns:
        The full commit hash.

    Raises:
        RepoError: If the download is incomplete.
    """
    # With --git-dir, git never falls back to the repo of this project itself
    command = ["git", "--git-dir", str(target / ".git"), "rev-parse", "--verify", "HEAD"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RepoError(f"The download in {target} is incomplete. Delete that folder and try again.")
    return result.stdout.strip()


def find_folder(target: Path, folder: str) -> str:
    """Check that a folder exists inside a repo.

    Args:
        target: The folder with the downloaded repo.
        folder: The folder inside the repo, or "." for the whole repo.

    Returns:
        The folder relative to the repo, always written in the same way.

    Raises:
        RepoError: If the folder does not exist or is outside the repo.
    """
    root = target.resolve()
    path = (root / folder).resolve()
    if not path.is_relative_to(root) or not path.is_dir():
        raise RepoError(f"The folder {folder} does not exist in this repo.")
    return path.relative_to(root).as_posix()


def get_collection_name(owner: str, repo: str, folder: str) -> str:
    """Create the name of the Chroma collection for one folder of a repo.

    Args:
        owner: The owner of the repo.
        repo: The name of the repo.
        folder: The indexed folder.

    Returns:
        A valid name. The code at the end makes it unique, because a folder can contain characters that Chroma refuses.

    Raises:
        None.
    """
    code = hashlib.sha256(f"{owner}/{repo}/{folder}".encode("utf-8")).hexdigest()[:12]
    return f"repo-{owner}-{repo}-{code}"


def find_source(name: str | None, folder: str | None) -> Source:
    """Find the indexed code that the user wants to ask about.

    Args:
        name: The repo as "owner/repo", or None for the scikit-learn code of the test set.
        folder: The indexed folder, only needed if several folders of the repo are indexed.

    Returns:
        The indexed code.

    Raises:
        RepoError: If the repo or folder is not indexed yet, or if the user has to choose a folder.
    """
    if name is None:
        if folder:
            raise RepoError("--folder only works together with --repo")
        return SCIKIT_LEARN

    owner, repo = parse_url(f"https://github.com/{name}")
    found = {}
    for collection in chromadb.PersistentClient(path=DATABASE).list_collections():
        m = collection.metadata or {}
        if m.get("owner") == owner and m.get("repo") == repo:
            found[m["folder"]] = Source(owner, repo, m["folder"], m["commit"], collection.name)

    command = f"uv run index.py https://github.com/{owner}/{repo}"
    if not found:
        raise RepoError(
            f"{owner}/{repo} is not indexed yet. Run:\n{command}" + (f" --folder {folder}" if folder else "")
        )
    options = "\n".join(f"--folder {f}" for f in sorted(found))
    if folder:
        folder = PurePosixPath(folder.replace("\\", "/")).as_posix()  # so that "src/" and "./src" also work
        if folder not in found:
            raise RepoError(f"This folder is not indexed yet. Run:\n{command} --folder {folder}\nOr choose:\n{options}")
        return found[folder]
    if len(found) > 1:
        raise RepoError(f"Several folders of {owner}/{repo} are indexed. Choose one:\n{options}")
    return next(iter(found.values()))
