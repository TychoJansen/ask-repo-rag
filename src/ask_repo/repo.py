"""Download public GitHub repos and find out where their code and index are stored.

How to use (this file is not run by itself):
    from ask_repo.repo import clone_repo
"""

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import chromadb

from ask_repo.config import DATABASE, DEFAULT_FOLDER, DEFAULT_REPO, REPOS
from ask_repo.logger import logger

GITHUB_URL = re.compile(r"https://github\.com/([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9._-]+?)(?:\.git)?/?")
COMMIT = re.compile(r"[0-9a-f]{40}")
# Without a login, private repos are never downloaded by accident
NO_LOGIN = {"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "GIT_LFS_SKIP_SMUDGE": "1", "LC_ALL": "C"}


@dataclass(frozen=True)
class Source:
    """The indexed code that questions are about."""

    owner: str
    repo: str
    folder: str
    commit: str
    collection: str

    def link(self, path: str, start: int, end: int) -> str:
        """Create a GitHub link to some lines of a file in this source.

        Args:
            path: The file, relative to the repo.
            start: The first line.
            end: The last line.

        Returns:
            The link, fixed to the indexed commit.
        """
        repo = f"{quote(self.owner, safe='')}/{quote(self.repo, safe='')}"
        return f"https://github.com/{repo}/blob/{quote(self.commit, safe='')}/{quote(path)}#L{start}-L{end}"


class RepoError(Exception):
    """A problem with a repo that the user can solve, with a clear message."""


@cache
def get_db() -> chromadb.ClientAPI:
    """Open the Chroma database once and reuse it.

    Returns:
        The database client.
    """
    return chromadb.PersistentClient(path=str(DATABASE))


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


def run_git(arguments: list[str], url: str) -> None:
    """Run a git command that downloads something, without ever asking for a login.

    Args:
        arguments: The git command, without "git" itself.
        url: The repo, for the error message.

    Raises:
        RepoError: If git is missing, or the repo or commit cannot be downloaded.
    """
    command = ["git", "-c", "credential.helper=", *arguments]
    try:
        result = subprocess.run(command, env=os.environ | NO_LOGIN, capture_output=True, text=True, errors="replace")
    except FileNotFoundError:
        raise RepoError("Git is not installed. Download it from https://git-scm.com") from None
    if result.returncode != 0:
        logger.debug("Git said: %s", result.stderr)
        if "not found" in result.stderr or "could not read Username" in result.stderr:
            raise RepoError(f"{url} does not exist or is private. Only public repos are supported.")
        raise RepoError(f"Could not download {url}:\n{result.stderr.strip()}")


def clone_repo(owner: str, repo: str, commit: str | None = None) -> Path:
    """Download a repo, or reuse it if it was downloaded before.

    Args:
        owner: The owner of the repo.
        repo: The name of the repo.
        commit: The full hash of the commit to use, or None for the newest version.

    Returns:
        The folder with the downloaded repo.

    Raises:
        RepoError: If the repo is missing or private, or the repo or commit cannot be downloaded.
    """
    if commit is not None and not COMMIT.fullmatch(commit):
        raise RepoError(f"Use the full commit hash of 40 characters, not {commit}")
    url = f"https://github.com/{owner}/{repo}"
    target = REPOS / f"{owner}__{repo}"
    if (target / ".git").exists():
        logger.info("Using the copy in %s. Delete that folder to download the newest version.", target)
    else:
        logger.info("Downloading %s", url)
        REPOS.mkdir(parents=True, exist_ok=True)
        # Without symlinks, no file can point outside the repo
        options = ["-c", "core.symlinks=false", "-c", "core.longpaths=true"]
        run_git(["clone", "--quiet", "--depth", "1", *options, "--", url, str(target)], url)

    if commit and get_commit(target) != commit:
        logger.info("Switching to commit %s", commit)
        git_dir = ["--git-dir", str(target / ".git"), "--work-tree", str(target)]
        run_git([*git_dir, "fetch", "--quiet", "--depth", "1", "origin", commit], url)
        run_git([*git_dir, "checkout", "--quiet", "--force", commit], url)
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
    """
    code = hashlib.sha256(f"{owner}/{repo}/{folder}".encode("utf-8")).hexdigest()[:12]
    return f"repo-{owner}-{repo}-{code}"


def list_sources() -> list[Source]:
    """Find every indexed repo folder.

    Returns:
        The indexed code, sorted by owner, repo and folder.
    """
    sources = []
    for collection in get_db().list_collections():
        m = collection.metadata or {}
        if all(isinstance(m.get(key), str) and m[key] for key in ("owner", "repo", "folder", "commit")):
            sources.append(Source(m["owner"], m["repo"], m["folder"], m["commit"], collection.name))
    return sorted(sources, key=lambda s: (s.owner, s.repo, s.folder))


def find_source(name: str | None = None, folder: str | None = None) -> Source:
    """Find the indexed code that the user wants to ask about.

    Args:
        name: The repo as "owner/repo", or None for the default repo in config.py.
        folder: The indexed folder, only needed if several folders of the repo are indexed.

    Returns:
        The indexed code.

    Raises:
        RepoError: If the repo or folder is not indexed yet, or if the user has to choose a folder.
    """
    if name is None:
        name, folder = DEFAULT_REPO, folder or DEFAULT_FOLDER

    owner, repo = parse_url(f"https://github.com/{name}")
    found = {s.folder: s for s in list_sources() if s.owner == owner and s.repo == repo}

    command = f"uv run -m ask_repo.index https://github.com/{owner}/{repo}"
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
