import os


def delete_h5_files(
    temp_dir: str = r"C:\Users\alira\AppData\Local\Temp",
) -> int:
    """Fast low-overhead deletion of top-level .h5 files with a single summary print."""
    deleted = 0
    unlink = os.unlink
    join = os.path.join
    try:
        with os.scandir(temp_dir) as it:
            for entry in it:
                if entry.name.lower().endswith(".h5") and entry.is_file(follow_symlinks=False):
                    try:
                        unlink(join(temp_dir, entry.name))
                        deleted += 1
                    except OSError:
                        pass
    except OSError:
        pass
    print(f"Deleted {deleted} .h5 file(s) from {temp_dir}")
    return deleted