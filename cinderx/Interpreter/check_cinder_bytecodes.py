# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Check that every override in cinder-bytecodes.c still applies to upstream.

The cases generator registers all `inst` definitions before any `macro`, so an
upstream `macro(X)` silently replaces a CinderX `override inst(X)`. An
`override op(X)` for a uop that upstream no longer defines is also accepted
without complaint and never used. Both cases drop CinderX behavior from the
generated interpreter without any error, so fail the regeneration instead.

Run with the cases generator directory on PYTHONPATH:
    check_cinder_bytecodes.py <upstream bytecodes.c> <cinder-bytecodes.c>
"""

import parser
import sys


def find_problems(upstream_path: str, cinderx_path: str) -> list[str]:
    upstream_macros = set()
    upstream_ops = set()
    for node in parser.parse_files([upstream_path]):
        if isinstance(node, parser.Macro):
            upstream_macros.add(node.name)
        elif isinstance(node, parser.InstDef) and node.kind == "op":
            upstream_ops.add(node.name)

    problems = []
    for node in parser.parse_files([cinderx_path]):
        if not isinstance(node, parser.InstDef) or "override" not in node.annotations:
            continue
        if node.kind == "inst" and node.name in upstream_macros:
            problems.append(
                f"override inst({node.name}) is replaced by upstream "
                f"macro({node.name}); override the uops it is made of instead"
            )
        elif node.kind == "op" and node.name not in upstream_ops:
            problems.append(f"override op({node.name}) does not match any upstream uop")
    return problems


def main() -> int:
    upstream_path, cinderx_path = sys.argv[1:]
    problems = find_problems(upstream_path, cinderx_path)
    for problem in problems:
        print(f"{cinderx_path}: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
