# SPDX-License-Identifier: MIT
"""Test NeuroPilot installation without network access or root privileges."""
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


installer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/npu-neuropilot"))


class InstallerTest(unittest.TestCase):
    def test_compiler_targets(self):
        probe = installer["supports_mdla3"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(probe.__globals__, INSTALL_DIR=Path(tmp)):
            compiler = Path(tmp) / "bin/ncc-tflite"
            compiler.parent.mkdir()
            for output, status, expected in (("mdla3.0", 0, True), ("mdla3.0 >&2", 0, True),
                                             ("mdla3.0 >&2", 1, False), ("vpu", 0, False)):
                with self.subTest(output=output, status=status):
                    compiler.write_text(f"#!/bin/sh\necho {output}\nexit {status}\n")
                    compiler.chmod(0o755)
                    self.assertEqual(probe(), expected)

    def test_upstream_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "mdw"
            lib = Path(tmp) / "lib"
            src.mkdir()
            for name, target in installer["COMPAT_SYMLINKS"].items():
                (src / target).touch()
                (src / name).symlink_to(target)
            installer["copy_contents"](src, lib)
            installer["install_compat_symlinks"](lib)
            for name, target in installer["COMPAT_SYMLINKS"].items():
                self.assertTrue((lib / name).samefile(lib / target))

    def test_missing_and_dangling_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp)
            alias = lib / "libapu_mdw.so"
            target = lib / "libapu_mdw.so.2.0.0"
            target.touch()
            installer["install_compat_symlinks"](lib)
            self.assertTrue(alias.samefile(target))
            self.assertFalse((lib / "libapusys_edma.so").is_symlink())
            alias.unlink()
            alias.symlink_to("missing")
            installer["install_compat_symlinks"](lib)
            self.assertTrue(alias.samefile(target))

    def test_preserve_newer_alias_and_regular_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp)
            for target in installer["COMPAT_SYMLINKS"].values():
                (lib / target).touch()
            newer = lib / "libapu_mdw.so.2.1.0"
            newer.touch()
            (lib / "libapu_mdw.so").symlink_to(newer.name)
            (lib / "libapusys_edma.so").touch()
            installer["install_compat_symlinks"](lib)
            self.assertTrue((lib / "libapu_mdw.so").samefile(newer))
            self.assertFalse((lib / "libapusys_edma.so").is_symlink())


if __name__ == "__main__":
    unittest.main()
