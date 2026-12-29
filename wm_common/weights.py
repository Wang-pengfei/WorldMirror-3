"""Local-first weight resolution and Hugging Face cache access."""
from pathlib import Path


def local_file(path, option, directory, filenames):
    if path is not None:
        # Do not dereference Hub snapshot symlinks: the underlying blob has no extension.
        local = Path(path).expanduser().absolute()
        if not local.is_file():
            raise FileNotFoundError(f'{option}: file not found: {local}')
        return local

    for name in filenames:
        local = directory / name
        if local.is_file():
            return local
    return None


def download(repo, revision, filename, option):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise RuntimeError(f'Install huggingface_hub or supply a local file with {option}.') from None

    # The Hub handles authentication, offline mode, concurrent downloads and cache reuse.
    try:
        return Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision))
    except Exception as exc:
        # Avoid surfacing signed URLs or request headers in shared demo errors.
        raise RuntimeError(
            f'Could not fetch {repo}/{filename} ({type(exc).__name__}). '
            f'Check Hub access, use `hf auth login` for private weights, or supply {option} locally.'
        ) from None
