import gzip
import pathlib
import pickle
from collections.abc import Sequence


def output_split_path(root_path: pathlib.Path, split: str, simplified: bool) -> pathlib.Path:
    output_root_name = "converted_simplified" if simplified else "converted"
    path = root_path / output_root_name / split
    path.mkdir(parents=True, exist_ok=True)
    return path


def frame_exists(path: pathlib.Path, index: int) -> bool:
    return (path / f"{index}.pkl").exists() or (path / f"{index}.pkl.gz").exists()


def write_sequence_lengths(path: pathlib.Path, lengths: Sequence[int]) -> None:
    target_path = path / "len.pkl"
    temporary_path = path / ".len.pkl.tmp"
    try:
        with temporary_path.open("wb") as file:
            pickle.dump(list(lengths), file)
        temporary_path.replace(target_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def write_frame(path: pathlib.Path, index: int, frame, *, compress: bool = False) -> None:
    if frame_exists(path, index):
        return
    frame_path = path / (f"{index}.pkl.gz" if compress else f"{index}.pkl")
    temporary_path = frame_path.with_name(f".{frame_path.name}.tmp")
    try:
        if compress:
            file = gzip.open(temporary_path, "wb", compresslevel=1)
        else:
            file = temporary_path.open("wb")
        with file:
            pickle.dump(frame, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(frame_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
