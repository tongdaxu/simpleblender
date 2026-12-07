"""Execution-conditioned backward slices for the explicit scene-code subset.

Track reaching definitions per invocation, not per source line. A dependency
edge is evidence of a possible contribution, not a causal render derivative.
"""
import ast
from collections import defaultdict
from types import ModuleType

import numpy as np

_MUTATORS = frozenset({
    'append', 'extend', 'insert', 'remove', 'pop', 'clear', 'sort', 'reverse',
    'update', 'setdefault', 'popitem', 'add', 'discard', 'difference_update',
    'intersection_update', 'symmetric_difference_update', 'fill', 'resize',
    'put', 'itemset', '__setitem__', '__delitem__',
})
_MUTABLE = (list, dict, set, bytearray, np.ndarray)


def root_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


class Statement(ast.NodeVisitor):
    def __init__(self):
        self.reads = set()
        self.writes = set()
        self.mutations = set()

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.reads.add(node.id)
        elif isinstance(node.ctx, (ast.Store, ast.Del)):
            self.writes.add(node.id)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            name = root_name(node)
            if name:
                self.mutations.add(name)
        self.generic_visit(node)

    visit_Subscript = visit_Attribute

    def visit_AugAssign(self, node):
        name = root_name(node.target)
        if name:
            self.reads.add(name)
            self.mutations.add(name)
        self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS:
            name = root_name(node.func.value)
            if name:
                self.mutations.add(name)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self.writes.add(node.name)
        for expr in (*node.decorator_list, *node.args.defaults,
                     *[x for x in node.args.kw_defaults if x is not None]):
            self.visit(expr)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.writes.add(node.name)
        for expr in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expr)

    def _visit_comprehension(self, node):
        # Iteration targets belong to the comprehension's own scope.
        bound = set()
        def read(expr):
            part = Statement()
            part.visit(expr)
            self.reads.update(part.reads - bound)
            self.mutations.update(part.mutations - bound)
        for gen in node.generators:
            read(gen.iter)
            bound.update(x.id for x in ast.walk(gen.target)
                         if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store))
            for condition in gen.ifs:
                read(condition)
        if isinstance(node, ast.DictComp):
            read(node.key)
            read(node.value)
        else:
            read(node.elt)

    visit_ListComp = _visit_comprehension
    visit_SetComp = _visit_comprehension
    visit_DictComp = _visit_comprehension
    visit_GeneratorExp = _visit_comprehension

    def visit_Lambda(self, node):
        # Conservative: include closed-over names from the expression.
        self.visit(node.body)


def statement_info(tree, spans):
    info = {}
    controls = defaultdict(set)
    # Compound headers must not read/write all the statements in their body.
    # Scope boundaries reset control ancestry, since calls have their own frames.
    def walk(node, parents=()):
        if isinstance(node, ast.stmt):
            span = spans.get(node.lineno, (node.lineno, node.end_lineno))
            spec = info.setdefault(span, Statement())
            controls[span].update(parents)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                spec.visit(node)
                for child in node.body:
                    walk(child, ())
                return
            compound = isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.If,
                                         ast.With, ast.AsyncWith, ast.Try,
                                         getattr(ast, 'TryStar', ast.Try), ast.Match))
            if compound:
                for field, value in ast.iter_fields(node):
                    if field in ('body', 'orelse', 'finalbody', 'handlers', 'cases'):
                        for child in value:
                            walk(child, (*parents, span))
                    elif isinstance(value, ast.AST):
                        spec.visit(value)
                    elif isinstance(value, list):
                        for child in value:
                            if isinstance(child, ast.AST):
                                spec.visit(child)
            else:
                spec.visit(node)
            return
        for child in ast.iter_child_nodes(node):
            walk(child, parents)
    walk(tree)
    return info, controls


class _Frame:
    def __init__(self, frame, caller):
        self.frame = frame
        self.caller = caller
        self.defs = {}
        self.headers = {}
        self.pending = None
        self.locals = set(frame.f_code.co_varnames + frame.f_code.co_cellvars)
        self.free = set(frame.f_code.co_freevars)
        if caller is not None:
            # All actual arguments are read by the caller statement. Binding
            # each formal to that event is conservative for multi-argument calls.
            self.defs.update((name, caller) for name in frame.f_locals)


class BackwardDependencies:
    def __init__(self, tree, spans, filename):
        self.spans = spans
        self.filename = filename
        self.info, self.controls = statement_info(tree, spans)
        self.frames = {}
        self.module = None
        self.nodes = []  # (source span, set of predecessor event IDs)
        # Retain mutated built-in containers to prevent identity reuse. This
        # also connects aliases and mutable arguments across function calls.
        self.mutable = {}

    def _owner(self, state, name):
        if name in state.locals:
            return state
        if name in state.free:
            f = state.frame.f_back
            while f is not None:
                parent = self.frames.get(id(f))
                if parent is not None and name in parent.locals:
                    return parent
                f = f.f_back
            return state
        return self.module if self.module is not None else state

    def _value(self, state, name):
        f = state.frame
        if name in state.locals or name in state.free or f.f_locals is f.f_globals:
            return f.f_locals.get(name)
        return f.f_globals.get(name)

    def _finish(self, state):
        event = state.pending
        if event is None:
            return
        span, _ = self.nodes[event]
        spec = self.info.get(span)
        if spec is not None:
            for name in spec.writes:
                self._owner(state, name).defs[name] = event
            for name in spec.mutations:
                obj = self._value(state, name)
                if isinstance(obj, _MUTABLE):
                    self.mutable[id(obj)] = (obj, event)
                elif obj is not None and not isinstance(obj, ModuleType):
                    # A module-rooted write (bpy.context... = ...) is not a
                    # new definition of bpy; treating it as one would spread
                    # unrelated object credit through every later bpy call.
                    self._owner(state, name).defs[name] = event
        state.pending = None

    def active_stack(self, frame):
        ids = []
        while frame is not None:
            state = self.frames.get(id(frame))
            if state is not None and state.pending is not None:
                ids.append(state.pending)
            frame = frame.f_back
        return tuple(ids)

    def trace(self, frame, event, arg=None):
        # The enclosing statement already represents comprehension expressions.
        # Do not apply its assignment targets inside synthetic Python frames.
        if frame.f_code.co_name in ('<listcomp>', '<setcomp>', '<dictcomp>', '<genexpr>'):
            return
        key = id(frame)
        if event == 'call' or key not in self.frames:
            caller = self.active_stack(frame.f_back)
            state = self.frames[key] = _Frame(frame, caller[0] if caller else None)
            if self.module is None:
                self.module = state
            if event == 'call':
                return
        state = self.frames[key]
        if event not in ('line', 'return', 'exception'):
            return
        previous = state.pending
        self._finish(state)
        if event == 'return':
            if state.caller is not None and previous is not None:
                self.nodes[state.caller][1].add(previous)
            self.frames.pop(key, None)
            return
        if event == 'exception':
            return
        span = self.spans.get(frame.f_lineno, (frame.f_lineno, frame.f_lineno))
        deps = set()
        spec = self.info.get(span)
        if spec is not None:
            for name in spec.reads | spec.mutations:
                definition = self._owner(state, name).defs.get(name)
                if definition is not None:
                    deps.add(definition)
                obj = self._value(state, name)
                if isinstance(obj, _MUTABLE):
                    entry = self.mutable.get(id(obj))
                    if entry is not None and entry[0] is obj:
                        deps.add(entry[1])
        for header in self.controls.get(span, ()):
            if header in state.headers:
                deps.add(state.headers[header])
        # Call-site dependency preserves enclosing control flow and arguments.
        if state.caller is not None:
            deps.add(state.caller)
        event_id = len(self.nodes)
        self.nodes.append((span, deps))
        state.pending = event_id
        state.headers[span] = event_id

    def expand(self, roots):
        seen = set()
        spans = set()
        pending = list(roots)
        while pending:
            event = pending.pop()
            if event in seen:
                continue
            seen.add(event)
            span, deps = self.nodes[event]
            spans.add(span)
            pending.extend(deps - seen)
        return sorted(spans)
