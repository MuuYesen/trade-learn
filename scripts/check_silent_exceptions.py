"""Find Python handlers that swallow a broad exception without reporting it."""

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

WIDE_EXCEPTIONS = {'Exception', 'BaseException'}
EXEMPTION = re.compile(r'#\s*silent-except:\s*\S')


def broad_exception(node):
    if node is None:
        return True
    if isinstance(node, ast.Tuple):
        return any(broad_exception(item) for item in node.elts)
    if isinstance(node, ast.Name):
        return node.id in WIDE_EXCEPTIONS
    return isinstance(node, ast.Attribute) and node.attr in WIDE_EXCEPTIONS


def empty(value):
    if value is None:
        return True
    if isinstance(value, ast.Constant):
        return value.value is None or value.value is False or value.value == '' or value.value == 0
    if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        return not value.elts
    if isinstance(value, ast.Dict):
        return not value.keys
    return (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
            and value.func.id in {'dict', 'list', 'set', 'tuple'} and not value.args
            and not value.keywords)


def silent(statement):
    if isinstance(statement, (ast.Pass, ast.Continue, ast.Break)):
        return True
    if isinstance(statement, (ast.Return, ast.Assign, ast.AnnAssign)):
        return empty(statement.value)
    return isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)


def find_violations(source):
    tree = ast.parse(source)
    comments = {
        token.start[0] for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT and EXEMPTION.search(token.string)
    }
    return sorted(
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler) and broad_exception(node.type)
        and node.lineno not in comments and all(silent(statement) for statement in node.body)
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', help='Git pathspecs relative to the repository root')
    args = parser.parse_args(argv)
    files = subprocess.check_output(['git', 'ls-files', '-z', '--', *args.paths])
    failures = 0
    for name in files.decode('utf-8').split('\0'):
        path = Path(name)
        if path.suffix != '.py' or path.is_symlink() or not path.is_file():
            continue
        try:
            with tokenize.open(path) as source:
                violations = find_violations(source.read())
        except (SyntaxError, UnicodeError) as error:
            print(f'{path}: cannot lint Python source: {error}', file=sys.stderr)
            failures += 1
            continue
        for line in violations:
            print(f'{path}:{line}: broad exception has a silent fallback')
            failures += 1
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
