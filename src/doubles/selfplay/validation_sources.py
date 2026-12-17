"""Close the explicit validation inputs over local Python imports.

The explicit inputs still cover exec-loaded drivers, Node, Rust and JSON. Parse
Python imports, including function-local imports and package initializers,
without executing them. A new dependency changes the required contract key set.
"""
import ast
from pathlib import Path


def import_closure(root: Path, seeds) -> set[str]:
    root = root.resolve()
    lookups = {}  # Only this walk; never retain an assumed unchanged directory.
    pending = list(seeds)
    found = set()

    def local(module):
        if module in lookups:
            return lookups[module]
        base = root.joinpath(*module.split('.'))
        candidates = [p for p in (base.with_suffix('.py'), base/'__init__.py') if p.is_file()]
        if len(candidates) > 1:
            raise ValueError('Ambiguous local validation import: ' + module)
        if candidates:
            p = candidates[0].resolve()
            if not p.is_relative_to(root):
                raise ValueError('Validation import outside workspace: ' + module)
            lookups[module] = p.relative_to(root).as_posix()
            return lookups[module]
        lookups[module] = None

    while pending:
        name = pending.pop()
        if name in found:
            continue
        found.add(name)
        if not name.endswith('.py'):
            continue
        path = (root/name).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Validation source outside workspace')
        package = name[:-3].split('/')[:-1]
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            modules = []
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = package[:len(package)-node.level+1] if node.level else []
                base = '.'.join(prefix + ([node.module] if node.module else []))
                modules = [base] + [base+'.'+a.name for a in node.names if a.name != '*']
            for module in modules:
                for end in range(1, len(module.split('.'))+1):
                    if dependency := local('.'.join(module.split('.')[:end])):
                        pending.append(dependency)
    return found
