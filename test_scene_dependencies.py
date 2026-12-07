"""Run with python -m unittest test_scene_dependencies (no Blender needed)."""
import ast
import sys
import unittest
from collections import defaultdict

from scene_dependencies import BackwardDependencies


def trace_source(source):
    tree = ast.parse(source)
    spans = {}
    for n in ast.walk(tree):
        if not isinstance(n, ast.stmt):
            continue
        end = n.end_lineno
        if hasattr(n, 'body') and isinstance(n.body, list) and n.body:
            end = max(n.lineno, n.body[0].lineno - 1)
        for line in range(n.lineno, end + 1):
            old = spans.get(line)
            if old is None or end - n.lineno < old[1] - old[0]:
                spans[line] = (n.lineno, end)
    filename = '<dependency-test>'
    tracker = BackwardDependencies(tree, spans, filename)
    roots = defaultdict(list)

    def trace(frame, event, arg):
        if frame.f_code.co_filename != filename:
            return None
        tracker.trace(frame, event, arg)
        if event == 'line':
            roots[frame.f_lineno].append(tracker.active_stack(frame)[0])
        return trace

    old = sys.gettrace()
    try:
        sys.settrace(trace)
        exec(compile(source, filename, 'exec'), {})
    finally:
        sys.settrace(old)
    return tracker, roots


def slice_lines(tracker, roots):
    return {line for lo, hi in tracker.expand(roots) for line in range(lo, hi + 1)}


class BackwardTests(unittest.TestCase):
    def test_geometry_loop(self):
        src = '''amplitude = 0.05
frequency = 3
verts = []
faces = []
for i in range(4):
    z = amplitude * i * frequency
    verts.append((i, 0, z))
    faces.append((i, i+1, i+2))
unused = 123
obj = (verts, faces)
'''
        t, r = trace_source(src)
        self.assertEqual(slice_lines(t, r[10]), set(range(1, 9)) | {10})

    def test_reassign_and_distinct_invocations(self):
        src = '''def mesh(verts):
    data = tuple(verts)
    return data
verts = []
verts.append(1)
a = mesh(verts)
verts = []
verts.append(2)
b = mesh(verts)
'''
        t, r = trace_source(src)
        a, b = slice_lines(t, r[6]), slice_lines(t, r[9])
        self.assertTrue({1, 2, 3, 4, 5, 6} <= a)
        self.assertTrue({1, 2, 3, 7, 8, 9} <= b)
        self.assertFalse(a & {7, 8, 9})
        self.assertFalse(b & {4, 5, 6})
        self.assertFalse(slice_lines(t, [r[2][1]]) & {4, 5, 6})

    def test_mutable_alias_and_argument(self):
        src = '''def fill(xs):
    for i in range(3):
        xs.append(i)
verts = []
alias = verts
fill(alias)
obj = tuple(verts)
'''
        t, r = trace_source(src)
        self.assertEqual(slice_lines(t, r[7]), set(range(1, 8)))

    def test_helper_return_and_local_dependencies(self):
        src = '''def vertices(scale):
    out = []
    for i in range(3):
        out.append(i * scale)
    return out
width = 2
verts = vertices(width)
obj = tuple(verts)
'''
        t, r = trace_source(src)
        self.assertEqual(slice_lines(t, r[8]), set(range(1, 9)))

    def test_control_and_executed_branch(self):
        src = '''flag = True
verts = []
if flag:
    verts.append(1)
else:
    verts.append(2)
obj = tuple(verts)
'''
        t, r = trace_source(src)
        self.assertEqual(slice_lines(t, r[7]), {1, 2, 3, 4, 7})

    def test_comprehension(self):
        src = 'i = 99\nscale = 2\nverts = [i * scale for i in range(4)]\nobj = tuple(verts)\n'
        t, r = trace_source(src)
        self.assertEqual(slice_lines(t, r[4]), {2, 3, 4})

    def test_module_mutation_not_global_definition(self):
        src = 'import math\nmath.test_geometry = 1\nobj = math.sin(0)\n'
        try:
            t, r = trace_source(src)
            self.assertEqual(slice_lines(t, r[3]), {3})
        finally:
            import math
            del math.test_geometry

    def test_overwritten_scalar(self):
        t, r = trace_source('a = 1\na = 2\nobj = a\n')
        self.assertEqual(slice_lines(t, r[3]), {2, 3})


if __name__ == '__main__':
    unittest.main()
