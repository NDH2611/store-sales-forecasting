"""Package hybrid_v2/ into a clean standalone zip for Kaggle GPU execution."""

from __future__ import annotations

import zipfile
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    out_zip = root / "outputs" / "hybrid-v2-source.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pattern in ("*.py", "configs/*.json"):
            for path in sorted(root.rglob(pattern)):
                if "__pycache__" in path.parts or "outputs" in path.parts:
                    continue
                arcname = Path("hybrid_v2") / path.relative_to(root)
                zf.write(path, arcname.as_posix())

    print(f"Built Kaggle bundle: {out_zip} ({out_zip.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
