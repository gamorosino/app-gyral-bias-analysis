"""Find the folder that holds the .tck bundles of a neuro/tcks input."""
from pathlib import Path


def resolve_tcks_dir(path):
    """brainlife passes <dataset>/tcks. Older datasets keep their bundles loose in
    <dataset>/ with no tcks/ folder, so fall back to the parent, and prefer a
    nested tcks/ when there is one (same rule as app-tract-transform)."""
    tcks_dir = Path(path).resolve()
    if not tcks_dir.is_dir():
        print(f"[WARN] tcks is not a directory: {tcks_dir}; using {tcks_dir.parent}")
        tcks_dir = tcks_dir.parent
    if (tcks_dir / "tcks").is_dir():
        tcks_dir = tcks_dir / "tcks"
    return tcks_dir
