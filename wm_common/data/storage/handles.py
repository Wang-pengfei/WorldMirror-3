"""Read-only H5 handles for immutable datasets and per-worker caching."""
import os
import threading

import h5py


def open_readonly(path, **options):
    """Use matching lock settings for immutable datasets in all worker paths."""
    return h5py.File(path, "r", locking=False, **options)


class H5FileCache:
    """Thread-safe per-worker LRU cache of open read-only H5 handles.

    Only the configuration is serialized. Spawned DataLoader workers open
    handles lazily and do not change the parent process's cache.
    """

    def __init__(self, max_open=8, libver=None, swmr=False):
        self.cache = {}
        self.lru = []
        self.max_open = max_open
        self.libver = libver
        self.swmr = swmr
        self._lock = threading.Lock()
        self._pid = os.getpid()

    def _open(self, path):
        kwargs = {}
        if self.libver is not None:
            kwargs["libver"] = self.libver
            kwargs["swmr"] = self.swmr
        return open_readonly(path, **kwargs)

    def get(self, path):
        if self._pid != os.getpid():
            # Never reuse a handle or an inherited lock after a worker fork.
            self.__setstate__(self.__getstate__())
        with self._lock:
            f = self.cache.get(path)
            if f is not None:
                self.lru.remove(path)
                self.lru.append(path)
                return f
            if len(self.cache) >= self.max_open:
                old = self.lru.pop(0)
                try:
                    self.cache[old].close()
                except Exception:
                    pass
                del self.cache[old]
            f = self._open(path)
            self.cache[path] = f
            self.lru.append(path)
            return f

    def close_all(self):
        with self._lock:
            for f in self.cache.values():
                try:
                    f.close()
                except Exception:
                    pass
            self.cache.clear()
            self.lru.clear()

    def __getstate__(self):
        return {"max_open": self.max_open, "libver": self.libver, "swmr": self.swmr}

    def __setstate__(self, state):
        self.max_open = state["max_open"]
        self.libver = state.get("libver")
        self.swmr = state.get("swmr", False)
        self.cache = {}
        self.lru = []
        self._lock = threading.Lock()
        self._pid = os.getpid()
