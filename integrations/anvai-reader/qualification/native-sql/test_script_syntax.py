"""Check optional workload entry points without importing their runtime dependencies."""

import os
from pathlib import Path
import unittest


class ScriptSyntax(unittest.TestCase):
    def test_qualification_scripts_compile(self):
        for root, dirs, files in os.walk(Path(__file__).resolve().parent):
            dirs[:] = [name for name in dirs if name not in ("target", "__pycache__")]
            if "pyvenv.cfg" in files:
                dirs.clear()
                continue
            for name in files:
                if name.endswith(".py"):
                    path = Path(root) / name
                    with self.subTest(script=path):
                        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
