"""Install flat modules together with their cached data assets.

The project keeps its scripts at the repository root so both
``python3 artneuron_robot.py`` and ``import tmem_dual`` work from a clone.
All runtime code resolves data relative to ``__file__``; this build hook
copies those data files next to the installed modules so the console script
``artneuron-robot`` also works from any working directory.
"""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent
DATA_FILES = (
    sorted(ROOT.glob("*.npz"))
    + sorted(ROOT.glob("*.tex"))
    + sorted(ROOT.glob("*.md"))
    + sorted((ROOT / "datacreated").glob("*.csv"))
)


class build_py_with_data(_build_py):
    def run(self):
        super().run()
        for src in DATA_FILES:
            dest = Path(self.build_lib) / src.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            self.copy_file(str(src), str(dest))


setup(cmdclass={"build_py": build_py_with_data})
