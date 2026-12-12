"""Run the pinned mutation engine with OmniTensor's behavioral operators."""

from __future__ import annotations

import sys
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from pathlib import Path


def disable_string_literal_mutations() -> None:
    """Remove only mutmut's prose-oriented string-literal operator."""
    from mutmut.mutation import mutators  # noqa: PLC0415

    mutators.mutation_operators[:] = [
        entry for entry in mutators.mutation_operators if entry[1] is not mutators.operator_string
    ]


def _detach_project_imports(modules: MutableMapping[str, object] | None = None) -> None:
    """Let Mutmut's sandbox import a fresh OmniTensor package."""
    loaded = sys.modules if modules is None else modules
    for name in tuple(loaded):
        if name == "omnitensor" or name.startswith("omnitensor."):
            loaded.pop(name, None)


@contextmanager
def without_string_literal_mutations() -> Iterator[None]:
    """Temporarily apply the project operator policy during source inspection."""
    from mutmut.mutation import mutators  # noqa: PLC0415

    original = list(mutators.mutation_operators)
    disable_string_literal_mutations()
    try:
        yield
    finally:
        mutators.mutation_operators[:] = original


def _prepare_training_links() -> None:
    """Preserve checkout-relative package links inside the mutation sandbox."""
    root = Path("mutants/packaging/omnitensor-training")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("src", "model-recipes"):
        destination = root / name
        target = Path("../..") / name
        if destination.is_symlink() and destination.readlink() == target:
            continue
        destination.symlink_to(target, target_is_directory=True)


def main() -> None:
    """Invoke mutmut after applying the project operator policy."""
    if sys.argv[1:2] == ["run"]:
        _prepare_training_links()
    disable_string_literal_mutations()
    _detach_project_imports()
    from mutmut.__main__ import cli  # noqa: PLC0415

    cli()


if __name__ == "__main__":
    main()
