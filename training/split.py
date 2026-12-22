"""Which training windows are held back for validation. Used by the training scripts, needs no PyTorch."""
import zlib


def held_out(groups, every: int) -> set:
    """About one in `every` groups, chosen by the name of the group alone.

    A choice that depends on the list of files changes as soon as one file is added or missing, for example when Kaggle downloads
    the data again for the next session. Windows the model has already learned from would then slip into the validation.
    """
    groups = sorted(set(groups))
    number = {g: zlib.crc32(repr(g).encode()) for g in groups}
    held = {g for g in groups if number[g] % every == 0}
    return held or set(sorted(groups, key=number.get)[:1])
