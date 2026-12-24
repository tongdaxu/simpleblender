"""Count static helper calls outside function definitions and in reachable helpers."""
import ast
import csv
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path


def calls(node):
    out = Counter()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            fn = child.func
            if isinstance(fn, ast.Name):
                out[fn.id] += 1
            elif isinstance(fn, ast.Attribute) and fn.attr.startswith('primitive_'):
                out['bpy.ops.mesh.' + fn.attr] += 1
    return out


def scan(path):
    try:
        tree = ast.parse(path.read_bytes())
        funcs = {n.name:n for n in tree.body if isinstance(n, ast.FunctionDef)}
        tree.body = [n for n in tree.body if not isinstance(n, ast.FunctionDef)]
        direct = calls(tree)
        used = direct.copy()
        pending = set(used) & funcs.keys()
        visited = set()
        while pending:
            name = pending.pop()
            visited.add(name)
            sub = calls(funcs[name])
            used.update(sub)
            pending.update((sub.keys() & funcs.keys()) - visited)
        return [(k,direct[k],used[k],','.join(a.arg for a in funcs[k].args.args) if k in funcs else '')
                for k in used if k in funcs or k.startswith('bpy.ops.mesh.')]
    except (OSError, SyntaxError, ValueError, RecursionError):
        return None


if __name__ == '__main__':
    root, output = map(Path, sys.argv[1:])
    paths = sorted(root.glob('*/iter_*/scene.py'))
    counts = defaultdict(Counter)
    signatures = defaultdict(Counter)
    errors = 0
    with Pool(24) as pool:
        for i, result in enumerate(pool.imap_unordered(scan, paths, chunksize=24),1):
            if result is None:
                errors += 1
                continue
            for name, direct, total, args in result:
                counts[name].update(scripts=1, direct_scripts=int(bool(direct)), direct=direct, total=total)
                signatures[name][args] += 1
            if i%5000 == 0:
                print(i,flush=True)
    print(len(paths), 'files;', errors,'skipped')
    with output.open('w') as f:
        w = csv.writer(f)
        w.writerow(['function','scripts','direct_scripts','direct_calls','all_calls','common_parameters'])
        for name,c in sorted(counts.items(),key=lambda kv:-kv[1]['scripts']):
            w.writerow([name,c['scripts'],c['direct_scripts'],c['direct'],c['total'],signatures[name].most_common(1)[0][0]])
