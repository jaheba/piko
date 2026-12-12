from typing import overload

from piko import DataFrame, _Compression, _Destination
from piko import read_parquet as read_parquet
from piko import scan_parquet as scan_parquet

__all__ = ["read_parquet", "scan_parquet", "write_parquet"]

@overload
def write_parquet(
    frame: DataFrame,
    file: None = None,
    *,
    compression: _Compression = "uncompressed",
    row_group_size: int | None = None,
    use_deprecated_int96_timestamps: bool = False,
    use_legacy_lists: bool = False,
    zstd_dict: bytes | None = None,
    page_entries: int = 65536,
) -> bytes: ...
@overload
def write_parquet(
    frame: DataFrame,
    file: _Destination,
    *,
    compression: _Compression = "uncompressed",
    row_group_size: int | None = None,
    use_deprecated_int96_timestamps: bool = False,
    use_legacy_lists: bool = False,
    zstd_dict: bytes | None = None,
    page_entries: int = 65536,
) -> None: ...
