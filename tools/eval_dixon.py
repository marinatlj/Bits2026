"""Verify the bundled adult Dixon reference locally using all five stacks."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muscledecode.myosegmentum import DEFAULT_ROOT, load_reference, load_stack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Carpeta del ZIP ya extraído")
    root = parser.parse_args().root
    references = load_reference(root)
    if not references:
        parser.error("El CSV no contiene mediciones")
    rows = []
    for (subject, stack), reference in sorted(references.items()):
        evaluated = load_stack(root, subject, stack, reference)
        rows.extend(evaluated["rows"])
        del evaluated
    matches = sum(r["matches_csv"] for r in rows)
    max_delta = max(max(abs(r["mean_delta"]), abs(r["median_delta"])) for r in rows)
    max_adjusted = max(100 * r["adjusted"] / r["voxels"] for r in rows)
    print(f"Bloques {len(references)} | Coincidencias con el CSV {matches}/{len(rows)}")
    print(f"Diferencia máxima de media o mediana {max_delta:.3f} puntos porcentuales")
    print(f"Mayor proporción de vóxeles ajustados en una máscara {max_adjusted:.1f} %")
    return 0 if matches == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
