"""Lightweight checks for notebook cell structure without requiring marimo installed."""
from pathlib import Path
import ast


def main():
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root/'notebooks').glob('*.py')):
        tree = ast.parse(path.read_text('utf-8'))
        count = sum(isinstance(n, ast.FunctionDef) and n.name == '_' for n in tree.body)
        assert count >= 3, f'{path.name} has too few cells'
        assert any(isinstance(n, ast.If) for n in tree.body), f'{path.name} needs __main__ entry'
        print(f'{path.name}: syntax OK; {count} cells')
    print('Static syntax/cell-structure check only; execute cells with `marimo export html`.')


if __name__ == '__main__':
    main()
