"""Exclusive output-directory allocation for new neural experiments."""
from pathlib import Path


def reserve_output_directory(path):
    """Create a new run directory; never reuse an existing path or symlink."""
    destination = Path(path)
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Refusing to reuse output path: {destination}. Choose a new directory."
        ) from exc
    return destination
