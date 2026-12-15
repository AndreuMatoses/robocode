"""Replace `__import__("os")` with a static `import os` in agent files, and verify.

Usage: python patch_dynamic_os_import.py <file.py> ...

Refuses a file that calls `__import__` with anything other than the literal "os".
After the patch it checks that the new syntax tree equals the old one with each
`__import__("os")` call replaced by the name `os`, plus one `import os` statement.
"""

import ast
import re
import sys
from pathlib import Path


class _Normalize(ast.NodeTransformer):
    """Turn each __import__("os") call into the name os."""

    def visit_Call(self, node: ast.Call) -> ast.AST:  # noqa: N802
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "__import__":
            args = node.args
            if (
                len(args) != 1
                or node.keywords
                or not isinstance(args[0], ast.Constant)
                or args[0].value != "os"
            ):
                raise SystemExit(
                    f"__import__ with another argument: {ast.unparse(node)}"
                )
            return ast.copy_location(ast.Name(id="os", ctx=ast.Load()), node)
        return node


def _without_import_os(tree: ast.Module) -> ast.Module:
    body = [
        n
        for n in tree.body
        if not (isinstance(n, ast.Import) and [a.name for a in n.names] == ["os"])
    ]
    return ast.Module(body=body, type_ignores=[])


for name in sys.argv[1:]:
    path = Path(name)
    old = path.read_text(encoding="utf-8")
    old_tree = ast.parse(old)
    expected = _without_import_os(_Normalize().visit(ast.parse(old)))
    new = re.sub(r"""__import__\(\s*(['"])os\1\s*\)""", "os", old)
    has_import_os = any(
        isinstance(n, ast.Import) and [a.name for a in n.names] == ["os"]
        for n in old_tree.body
    )
    if not has_import_os:
        lines = new.splitlines(keepends=True)
        # After the module docstring (if any), before the first statement after it.
        first = old_tree.body[0]
        at = (
            first.end_lineno
            if isinstance(first, ast.Expr)
            and isinstance(getattr(first, "value", None), ast.Constant)
            else 0
        )
        lines.insert(at, "import os\n")
        new = "".join(lines)
    got = _without_import_os(ast.parse(new))
    if ast.dump(got) != ast.dump(expected):
        raise SystemExit(f"{name}: the patched tree differs beyond the import")
    if "__import__" in new:
        raise SystemExit(f"{name}: an __import__ remains")
    path.write_text(new, encoding="utf-8")
    print(f"{name}: {old.count('__import__')} dynamic imports replaced; tree verified")
