"""Fetch only the two P000 clips from pinned TartanAir release ZIPs."""
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256
from http.client import HTTPException
from io import SEEK_CUR, SEEK_END, SEEK_SET
from pathlib import Path
from ssl import create_default_context, get_default_verify_paths
from tempfile import TemporaryDirectory
from time import sleep
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zlib import crc32

# Repository, revision, directory, camera, depth and RGB archive sizes.
RELEASES = {
    "tartanair": (
        "tartanair", "65e00180ea952475878a748543e11e9ec20beaac",
        "abandonedfactory/Easy", "left", 2998317429, 7074777614,
    ),
    "tartanair_v2": (
        "tartanair2", "b0741b7ff88f097bf1f9a066bb34f2bb1a0bf20d",
        "AbandonedCable/Data_easy", "lcam_front", 5445184075, 15295843788,
    ),
}


# SHA-256 of the concatenated file digests in request order, grouped by ZIP.
CHECKSUMS = {
    "depth_left.zip": "8bdf16360d4677fcd3013184aec4199eec9bc3cdcd24143c210c16e3348480cf",
    "image_left.zip": "eed3c94ff69191ac1446509f2769da80e39511ec8bfba8bcc784f26a5b97eb59",
    "depth_lcam_front.zip": "e795ef2b66dd154f9798d0b6daf32a3270143885c9144797ad415a10142130da",
    "image_lcam_front.zip": "51c30030e9230a5503e29feeaa8c4b8eef919505cc99bcd0e2ea0d375cdafffa",
}


def verified(root, names, expected):
    digest = sha256()
    for name in names:
        path = root / name
        if not path.is_file() or path.stat().st_size > 4 * 1024**2:
            return False
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest() == expected


@cache
def tls_context():
    # Relocated Conda environments can point OpenSSL to a missing certificate store.
    paths = get_default_verify_paths()
    if not paths.cafile and not paths.capath:
        import certifi

        return create_default_context(cafile=certifi.where())
    return create_default_context()


def fetch(url, size, start, end):
    """Read [start, end) and never accept a fallback to a full archive."""
    if not 0 <= start < end <= size or end - start > 16 * 1024**2:
        raise ValueError(f"Unexpected ZIP range {start}:{end}")
    request = Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=60, context=tls_context()) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{size}":
                    raise ValueError(f"Expected HTTP range support for {url}. No full archive will be downloaded.")
                data = response.read(end - start)
                if len(data) != end - start:
                    raise OSError("Incomplete ZIP range")
                return data
        except (OSError, HTTPException) as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed to read {url}. Retry to reuse verified files.") from exc
            sleep(2**attempt)


class RemoteZip:
    """Seekable input for ZipFile. Keep the central directory and each member read bounded."""

    def __init__(self, url, size):
        self.url, self.size = url, size
        self.pos = self.offset = 0
        self.buffer = b""

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=SEEK_SET):
        self.pos = {SEEK_SET: 0, SEEK_CUR: self.pos, SEEK_END: self.size}[whence] + offset
        return self.pos

    def read(self, n=-1):
        start = self.pos
        end = self.size if n < 0 else min(start + n, self.size)
        if end <= start:
            return b""
        if not self.offset <= start <= end <= self.offset + len(self.buffer):
            # ZipFile reads several adjacent records near EOF before the directory.
            self.offset = min(start, max(0, self.size - 65536))
            self.buffer = fetch(self.url, self.size, self.offset, end)
        self.pos = end
        return self.buffer[start - self.offset:end - self.offset]

    def member(self, info):
        # Include room for the local header. ZipFile handles ZIP64 and checks the CRC.
        start = info.header_offset
        return start, fetch(self.url, self.size, start, min(self.size, start + info.compress_size + 512))


def extract(url, size, root, names):
    archive_name = url.rsplit("/", 1)[1]
    expected = CHECKSUMS[archive_name]
    if verified(root, names, expected):
        print(f"{archive_name}: verified cached files", flush=True)
        return
    reader = RemoteZip(url, size)
    with ZipFile(reader) as archive, ThreadPoolExecutor(max_workers=8) as pool:
        missing = []
        for name in names:
            info = archive.getinfo(name)
            if info.file_size > 4 * 1024**2:
                raise ValueError(f"Unexpected size for {name}")
            path = root / name
            if path.is_file() and path.stat().st_size == info.file_size and crc32(path.read_bytes()) == info.CRC:
                continue
            missing.append((info, path))
        print(f"{archive_name}: fetching {len(missing)} of {len(names)} files", flush=True)
        for i in range(0, len(missing), 16):
            batch = missing[i:i + 16]
            ranges = pool.map(reader.member, [info for info, _ in batch])
            for (info, path), block in zip(batch, ranges, strict=True):
                reader.offset, reader.buffer = block
                data = archive.read(info)
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as tmp:
                    temp = Path(tmp) / "verified"
                    temp.write_bytes(data)
                    temp.replace(path)
            print(f"{archive_name}: {i + len(batch)}/{len(missing)} downloaded", flush=True)
    if not verified(root, names, expected):
        raise ValueError(f"Sample SHA-256 mismatch for {archive_name}")


def download(root):
    print("TartanAir V1 and V2: about 230 MB to download on first use", flush=True)
    inputs = {}
    for source, (repo, revision, scene, camera, depth_size, rgb_size) in RELEASES.items():
        print(f"Preparing {scene}/P000 frames 0–127", flush=True)
        base = f"https://huggingface.co/datasets/theairlabcmu/{repo}/resolve/{revision}/{scene}"
        prefix = f"{scene}/P000"
        ext = "npy" if source == "tartanair" else "png"
        depth = [f"{prefix}/depth_{camera}/{i:06d}_{camera}_depth.{ext}" for i in range(128)]
        rgb = [f"{prefix}/image_{camera}/{i:06d}_{camera}.png" for i in range(128)]
        extract(f"{base}/depth_{camera}.zip", depth_size, root, [f"{prefix}/pose_{camera}.txt", *depth])
        extract(f"{base}/image_{camera}.zip", rgb_size, root, rgb)
        inputs[source] = [{"path": str(root / prefix), "limit": 64}]
    return inputs


def prepare_validation(inputs, destination):
    """Keep the second half outside data/ so indexing cannot include it in training."""
    from .check import inspect
    from .convert import tartan
    from .pack import publish

    for source, version in (("tartanair", "v1"), ("tartanair_v2", "v2")):
        path = Path(inputs[source][0]["path"])
        output = destination / version / "P000.h5"
        stream, count = tartan(source, path, 64, "lcam_front", start=64)
        if count != 64:
            raise ValueError(f"Incomplete validation clip for {source}")
        publish(source, output, {None: (stream, count)})
        inspect(output, source, None, None)
        print(f"{source}: validation frames 64–127 checked", flush=True)
