"""
Many datasets need to scan their on-disk layout once at construction time to
build a metadata index (scene list, frame list, start indices, ...). On a FUSE
network filesystem each `os.listdir` round-trip is slow, so we persist the
index to a single cache file (h5 / pickle / npz) and re-use it on subsequent
runs.

In a distributed (DDP) launch, *every* rank instantiates the dataset. If each
of the N ranks scanned and wrote the cache concurrently we would: (a) hammer
the storage with N redundant scans, and (b) race on the cache file write,
producing torn/half-written files.

`load_or_build_cache` solves this with the same "ASE pattern":

  - if cache exists, every rank loads it directly (fast path).
  - else, only rank-0 builds the index and writes the cache atomically
    (tmp file + os.rename), the other ranks block on `dist.barrier()`.
  - after the barrier, non-rank-0 processes poll the cache file with a small
    retry loop (filesystem visibility on FUSE is not always immediate).
  - if rank-0 build failed for some reason, non-rank-0 falls back to building
    locally without saving — degraded but functional.

This helper is *format-agnostic*: callers pass their own `load_fn`/`save_fn`
which encapsulate the h5/pickle/... details. `build_fn` populates `self.*`
attributes as the dataset expects.
"""

import errno
import os
import os.path as osp
import pickle
import shutil
import time
from contextlib import suppress
from tempfile import NamedTemporaryFile


try:
    import torch.distributed as _dist
    _DIST_AVAILABLE = True
except ImportError:  # pragma: no cover
    _DIST_AVAILABLE = False


def get_rank() -> int:
    """Current process rank in the default process group, 0 if non-distributed."""
    if _DIST_AVAILABLE and _dist.is_available() and _dist.is_initialized():
        return _dist.get_rank()
    return 0


def barrier():
    """`dist.barrier()` no-op if torch.distributed is not initialized."""
    if _DIST_AVAILABLE and _dist.is_available() and _dist.is_initialized():
        _dist.barrier()


def save_metadata_pickle(cache_file, metadata):
    """Publish an already-built local index without exposing partial pickles to other ranks."""
    # Called on a cache miss only: a barrier here would hang if another rank hit the cache.
    if get_rank() != 0:
        return
    tmp_path = None
    try:
        with NamedTemporaryFile(dir=osp.dirname(cache_file) or ".",
                                prefix=osp.basename(cache_file) + ".tmp.", delete=False) as f:
            tmp_path = f.name
            pickle.dump(metadata, f)
        os.replace(tmp_path, cache_file)
        tmp_path = None
    except (OSError, pickle.PickleError) as exc:
        # Read-only dataset roots are valid; the index is still usable in memory.
        print(f"Could not save metadata cache {cache_file}: {exc}")
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                os.remove(tmp_path)


def cache_is_ready(cache_file) -> bool:
    """True when `cache_file` exists and is not mid-publish.

    `_robust_publish` falls back to copying straight into the destination on
    object-store mounts that cannot rename large objects. That copy is not
    atomic, so it holds a small `<cache_file>.publishing` marker for its
    duration. Any code that opens a cache written through `_robust_publish`
    must gate on this instead of a bare `os.path.exists`, or it can read a
    half-written file.
    """
    return osp.exists(cache_file) and not osp.exists(cache_file + ".publishing")


def load_or_build_cache(cache_file, load_fn, build_fn, save_fn,
                        name="Dataset", max_retries=10, retry_delay=2):
    """Coordinate metadata-cache creation across DDP ranks.

    Args:
        cache_file: path to the persistent cache (h5/pkl/...).
        load_fn:    callable(cache_file) -> None. Reads the cache and
                    populates the dataset's attributes (`self.scenes`, ...).
                    Raises on corruption / partial reads.
        build_fn:   callable() -> None. Scans the filesystem and populates
                    the dataset's attributes from scratch. Must be safe to
                    call from rank-0 only (it doesn't touch the cache file).
        save_fn:    callable(tmp_path) -> None. Writes the built attributes
                    to a *temporary* file. The caller is then renamed to
                    `cache_file` atomically. Should NOT call os.rename itself.
        name:       short tag used in log messages.
        max_retries / retry_delay:
                    how long non-rank-0 ranks poll for the cache after the
                    barrier (FUSE visibility lag tolerance).

    Behavior:
        - Fast path: cache exists -> every rank just `load_fn`s.
        - Slow path: rank 0 builds + writes (tmp -> rename) while other ranks
          hit the barrier; afterwards the others poll-and-load.
        - On unrecoverable load failure on non-rank-0, falls back to a local
          rebuild (no cache write) so training can still proceed.
    """
    rank = get_rank()
    tag = f"[{name}][Rank {rank}]"

    # Invariant: EVERY rank must reach exactly ONE barrier() per call, regardless
    # of which path it takes. The fast path must NOT return early (an early return
    # would let a rank that sees the cache skip the barrier while a slower rank
    # that misses it — FUSE visibility lag — blocks on the barrier forever → DDP
    # hang). So we track `loaded` and always fall through to a single barrier.
    loaded = False

    # ---------- fast path: cache exists, every rank reads it ----------
    if cache_is_ready(cache_file):
        print(f"{tag} Loading cached metadata from {cache_file}")
        try:
            load_fn(cache_file)
            loaded = True
        except Exception as e:
            print(f"{tag} Failed to load cache: {e}. Will rebuild...")

    # ---------- slow path: rank-0 builds + writes (only if not already loaded) --
    if not loaded and rank == 0:
        print(f"[{name}][Rank 0] Building metadata from filesystem...")
        build_fn()
        loaded = True  # rank-0 attributes are now populated
        tmp_path = f"{cache_file}.tmp.{os.getpid()}"
        try:
            save_fn(tmp_path)
            _robust_publish(tmp_path, cache_file, tag=f"[{name}][Rank 0]")
            print(f"[{name}][Rank 0] Cached metadata written to {cache_file}")
        except Exception as e:
            print(f"[{name}][Rank 0] Failed to write cache: {e}")
            if osp.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    # ---------- synchronize all ranks (unconditional: exactly one barrier) ------
    barrier()

    # ---------- non-rank-0 that hasn't loaded yet: poll-and-load ----------
    if not loaded and rank != 0:
        for attempt in range(max_retries):
            if cache_is_ready(cache_file):
                try:
                    load_fn(cache_file)
                    print(f"{tag} Successfully loaded cache after rank 0 created it")
                    loaded = True
                    break
                except Exception as e:
                    print(f"{tag} Attempt {attempt + 1}/{max_retries} failed: {e}")
            else:
                print(f"{tag} Waiting for cache file... attempt "
                      f"{attempt + 1}/{max_retries}")
            time.sleep(retry_delay)

        # last-resort: build locally without saving so the run can still proceed
        if not loaded:
            print(f"{tag} Failed to load cache after {max_retries} attempts; "
                  f"building locally (no cache write).")
            build_fn()


def _robust_publish(src, dst, tag="[cache]", max_retries=5):
    """Publish a freshly-written cache from ``src`` to ``dst`` reliably.

    On regular POSIX filesystems ``os.replace`` is atomic and instantaneous.
    On some object-storage FUSE mounts, renaming a multi-GB file fails
    with ``OSError: [Errno 5] I/O error`` even though the
    bytes were written fine -- the mount simply has no server-side atomic
    rename for large objects.

    Strategy:
        1. Try ``os.replace`` with exponential backoff (fast path on POSIX).
        2. Fallback to ``shutil.copyfile(src, staging) + os.replace(staging,
           dst)`` so the target is still published atomically within the same
           directory. Skipped when step 1 failed with ``EIO``: a mount that
           cannot rename the cache cannot rename an equally large staging copy
           either, and every attempt would waste a full multi-GB copy.
        3. Some object-store FUSE mounts cannot rename multi-GB objects at all.
           As a last resort, copy directly to ``dst`` while a small
           ``dst.publishing`` marker prevents cooperating readers from opening
           the partial file. Remove a partial destination on every failure.
        4. Best-effort cleanup of temporary files and the marker.
    """
    last_err = None
    marker = dst + ".publishing"
    rename_unsupported = False

    def _clear_marker():
        if osp.exists(marker):
            try:
                os.remove(marker)
            except OSError:
                pass

    for attempt in range(max_retries):
        try:
            os.replace(src, dst)
            _clear_marker()
            return
        except OSError as e:
            last_err = e
            # EIO here means the mount has no server-side rename for an object
            # this large, so the staged copy below is doomed as well.
            rename_unsupported = e.errno == errno.EIO
            print(f"{tag} os.replace attempt {attempt + 1}/{max_retries} "
                  f"failed: {e}")
            time.sleep(2 ** attempt)

    if not rename_unsupported:
        print(f"{tag} Falling back to copyfile+replace for {src} -> {dst}")
        staging = dst + f".staging.{os.getpid()}"
        for attempt in range(max_retries):
            try:
                # Prefer an atomic publish: copy to a same-dir staging file,
                # then os.replace(staging, dst). If the replace fails, let the
                # OSError propagate to the retry loop (cleaning up staging
                # first) rather than copyfile-ing directly into dst -- a direct
                # copy is NOT atomic and a concurrent reader could observe a
                # half-written dst.
                shutil.copyfile(src, staging)
                os.replace(staging, dst)
                try:
                    os.remove(src)
                except OSError:
                    pass
                _clear_marker()
                return
            except OSError as e:
                last_err = e
                print(f"{tag} copyfile attempt {attempt + 1}/{max_retries} "
                      f"failed: {e}")
                if osp.exists(staging):
                    try:
                        os.remove(staging)
                    except OSError:
                        pass
                time.sleep(2 ** attempt)

    # Last resort for object-store mounts where every large-object rename
    # fails. The marker is deliberately small: creating/removing it is supported
    # even on mounts that cannot rename the cache itself. Readers gate on
    # cache_is_ready(), which ignores dst while this marker exists.
    print(f"{tag} Rename unsupported; publishing via marker-guarded in-place "
          f"copy for {src} -> {dst}")
    try:
        with open(marker, "w", encoding="utf-8") as marker_file:
            marker_file.write(f"pid={os.getpid()}\nsrc={src}\n")
            marker_file.flush()
            os.fsync(marker_file.fileno())

        for attempt in range(max_retries):
            try:
                if osp.exists(dst):
                    os.remove(dst)
                shutil.copyfile(src, dst)
                try:
                    os.remove(src)
                except OSError:
                    pass
                os.remove(marker)
                return
            except OSError as e:
                last_err = e
                print(f"{tag} guarded copy attempt {attempt + 1}/{max_retries} "
                      f"failed: {e}")
                if osp.exists(dst):
                    try:
                        os.remove(dst)
                    except OSError:
                        pass
                time.sleep(2 ** attempt)
    finally:
        _clear_marker()
        if osp.exists(src):
            try:
                os.remove(src)
            except OSError:
                pass

    raise RuntimeError(
        f"{tag} Failed to publish cache file {src} -> {dst}: {last_err}"
    )
