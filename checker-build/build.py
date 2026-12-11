#!/usr/bin/env python3
"""Compile the needed, unmodified SoftFloat 3e sources locally; no installs."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess

base = Path(".")  # Run in checker-build beside the unpacked upstream archive.
source = base / "SoftFloat-3e/source"
special = source / "ARM-VFPv2-defaultNaN"
names = ["f16_to_f32.c", "f32_mul.c", "softfloat_state.c",
         "s_normSubnormalF16Sig.c", "s_normSubnormalF32Sig.c",
         "s_roundPackToF32.c", "s_countLeadingZeros16.c",
         "s_countLeadingZeros32.c", "s_countLeadingZeros8.c",
         "s_shiftRightJam32.c", "s_shortShiftRightJam64.c"]
special_names = ["s_f16UIToCommonNaN.c", "s_commonNaNToF32UI.c",
                 "s_propagateNaNF32UI.c", "softfloat_raiseFlags.c"]
sources = [base / "oracle.c"] + [source / n for n in names] + [special / n for n in special_names]
output = base / ("oracle.dylib" if platform.system() == "Darwin" else "oracle.so")
cmd = ["clang", "-std=c11", "-O2", "-fPIC",
       "-dynamiclib" if platform.system() == "Darwin" else "-shared",
       "-DSOFTFLOAT_FAST_INT64", "-DINLINE_LEVEL=0",
       "-I" + str(base), "-I" + str(source / "include"), "-I" + str(special),
       *map(str, sources), "-o", str(output)]
completed = subprocess.run(cmd, capture_output=True, text=True)
(base / "build.log").write_text(completed.stdout + completed.stderr)
if completed.returncode:
    raise SystemExit(completed.stderr)
record = {
    "upstream_url": "https://www.jhauser.us/arithmetic/SoftFloat-3e.zip",
    "upstream_archive_sha256": hashlib.sha256((base / "SoftFloat-3e.zip").read_bytes()).hexdigest(),
    "release": "3e", "specialization": "ARM-VFPv2-defaultNaN",
    "compiler": subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
    "command": cmd, "upstream_sources_modified": False,
    "compiled_sources": {str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    "library": str(output.relative_to(base)),
    "library_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    "scope": "minimal result oracle, not a complete SoftFloat or TestFloat validation"
}
(base / "build-manifest.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({"status": "built", "library": str(output), "source_count": len(sources)}))
