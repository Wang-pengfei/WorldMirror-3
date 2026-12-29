"""H5 scenes indexed by frame name. Keep open files local to each loader worker."""
import os.path as osp

from wm_common.data.storage.handles import H5FileCache


class NamedFrames:
    frame_key = str

    def _get_h5(self, scene):
        if getattr(self, "_h5_cache", None) is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
            self._frame_maps = {}
        return self._h5_cache.get(osp.join(self.ROOT, scene + ".h5"))

    def _frame_map(self, scene, f):
        if scene not in self._frame_maps:
            names = f["frame_names"].asstr()[:]
            self._frame_maps[scene] = {self.frame_key(n): i for i, n in enumerate(names)}
        return self._frame_maps[scene]

    def __del__(self):
        if getattr(self, "_h5_cache", None) is not None:
            self._h5_cache.close_all()
