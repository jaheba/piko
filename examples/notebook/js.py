"""Browser APIs available in Piko notebook cells."""

from _browser import fetch
from _browser import file_size as _file_size
from _browser import read_range as _read_range

__all__ = ["fetch", "open_url"]


def open_url(url):
    """Open a seekable binary stream. Requests start on the first read or end seek."""
    return _RemoteFile(url)


class _RemoteFile:
    def __init__(self, url):
        self.url = url
        self._size = None
        self._pos = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        if whence == 1:
            offset += self._pos
        elif whence == 2:
            # Each Parquet collection seeks to the end before reading the footer.
            self._size = _file_size(self.url)
            offset += self._size
        elif whence != 0:
            raise ValueError("invalid whence")
        if offset < 0:
            raise ValueError("negative seek position")
        self._pos = offset
        return offset

    def read(self, size=-1):
        if self._size is None:
            self._size = _file_size(self.url)
        remaining = self._size - self._pos
        if remaining <= 0 or size == 0:
            return b""
        size = remaining if size < 0 else min(size, remaining)
        data = _read_range(self.url, self._pos, size, self._size)
        self._pos += size
        return data
