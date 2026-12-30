"""Conservative, host-only specialization of control flow in one DSL entry.

This shared adapter reuses TA's load_semantics scalar/boolean evaluator.
It adds known ``None``/present-pointer identity, immutable constexpr string
comparisons with literals, and conservative local-binding
tracking. It does not execute DSL, import its module, or specialize helpers.
``complete`` describes branch resolution within the entry;
it is not a guarantee that every access or dependency has been understood.
"""
from __future__ import annotations

import ast
import copy
from collections.abc import Mapping


_UNKNOWN = object()
_PRESENT = object()


def _names_written(node):
    """Overapproximate names changed by this statement, excluding nested scopes."""
    names = set()

    class Written(ast.NodeVisitor):
        def visit_Name(self, item):
            if isinstance(item.ctx, (ast.Store, ast.Del)):
                names.add(item.id)

        def visit_FunctionDef(self, item):
            names.add(item.name)

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, item):
            names.add(item.name)

        def visit_Lambda(self, item):
            pass

        def visit_ExceptHandler(self, item):
            if item.name:
                names.add(item.name)
            self.generic_visit(item)

        def visit_Import(self, item):
            names.update(alias.asname or alias.name.split('.')[0]
                         for alias in item.names)

        def visit_ImportFrom(self, item):
            names.update(alias.asname or alias.name for alias in item.names)

    Written().visit(node)
    return names


def _string_selector(expression):
    """Return the formal and literal of a supported string comparison."""
    if not (isinstance(expression, ast.Compare) and len(expression.ops) == 1
            and isinstance(expression.ops[0], (ast.Eq, ast.NotEq))):
        return None
    formal, literal = expression.left, expression.comparators[0]
    if isinstance(formal, ast.Constant):
        formal, literal = literal, formal
    if isinstance(formal, ast.Name) and isinstance(literal, ast.Constant) and type(literal.value) is str:
        return formal.id, literal.value
    return None


def _same_value(left, right):
    if left is _PRESENT or right is _PRESENT:
        return left is right
    return type(left) is type(right) and left == right


class _Specializer:
    def __init__(self, load_api, entry_name, expression_constants):
        self.load_api = load_api
        self.expression_constants = expression_constants
        self.report = {
            'entry_function': entry_name,
            'scope': 'entry_function_only',
            'decisions': [],
            'unresolved': [],
            'complete': True,
        }

    @staticmethod
    def _scalar_environment(env):
        return {name: value for name, value in env.items()
                if type(value) in (bool, int, float)}

    def _scalar(self, expression, env):
        if isinstance(expression, ast.Constant) and expression.value is None:
            return None
        if isinstance(expression, ast.Name):
            return env.get(expression.id, _UNKNOWN)
        try:
            result = self.load_api.resolve_static_scalar(
                expression, self._scalar_environment(env))
        except (ArithmeticError, TypeError, ValueError):
            return _UNKNOWN
        return _UNKNOWN if result is None else result

    def _boolean(self, expression, env):
        # Never discard a predicate containing an operation with possible effects.
        if any(isinstance(n, (ast.Call, ast.NamedExpr, ast.Await, ast.Yield,
                              ast.YieldFrom)) for n in ast.walk(expression)):
            return None
        if isinstance(expression, ast.Compare) and len(expression.ops) == 1:
            op = expression.ops[0]
            other = expression.comparators[0]
            selector = _string_selector(expression)
            if selector is not None:
                name, literal = selector
                value = self.expression_constants.get(name, _UNKNOWN)
                if value is None or type(value) is str:
                    return value == literal if isinstance(op, ast.Eq) else value != literal
                return None
            if isinstance(op, (ast.Is, ast.IsNot)):
                left = self._scalar(expression.left, env)
                right = self._scalar(other, env)
                # Only None identity is supported, never pointer identity.
                if left is None and right is not _UNKNOWN:
                    result = right is None
                    return not result if isinstance(op, ast.IsNot) else result
                if right is None and left is not _UNKNOWN:
                    result = left is None
                    return not result if isinstance(op, ast.IsNot) else result
                return None
        if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, ast.Not):
            value = self._boolean(expression.operand, env)
            return None if value is None else not value
        if isinstance(expression, ast.BoolOp):
            values = [self._boolean(item, env) for item in expression.values]
            if isinstance(expression.op, ast.And):
                return False if False in values else (None if None in values else True)
            if isinstance(expression.op, ast.Or):
                return True if True in values else (None if None in values else False)
        try:
            return self.load_api.resolve_static_bool_expr(
                expression, self._scalar_environment(env))
        except (ArithmeticError, TypeError, ValueError):
            return None

    def _record(self, statement, result, reason=None):
        record = {
            'line': getattr(statement, 'lineno', None),
            'kind': type(statement).__name__,
            'condition': ast.unparse(statement.test),
        }
        if result is None:
            record['reason'] = reason or 'predicate_not_statically_resolved'
            self.report['unresolved'].append(record)
        else:
            record['selected'] = 'body' if result else 'orelse'
            self.report['decisions'].append(record)

    def _preserve_unsupported(self, statement, env):
        """Keep unusual control regions intact, and do not retain stale bindings."""
        for item in ast.walk(statement):
            if isinstance(item, (ast.If, ast.While, ast.IfExp)):
                self._record(item, None, 'inside_unsupported_control_region')
        for name in _names_written(statement):
            env.pop(name, None)
        return [statement]

    def _statement(self, statement, env):
        if isinstance(statement, ast.If):
            decision = self._boolean(statement.test, env)
            self._record(statement, decision)
            # A walrus in an unresolved predicate must invalidate its old value.
            for name in _names_written(statement.test):
                env.pop(name, None)
            if decision is not None:
                selected = statement.body if decision else statement.orelse
                return self.block(selected, env)
            body_env, else_env = env.copy(), env.copy()
            statement.body = self.block(statement.body, body_env)
            if not statement.body:
                statement.body = [ast.copy_location(ast.Pass(), statement)]
            statement.orelse = self.block(statement.orelse, else_env)
            env.clear()
            env.update({name: value for name, value in body_env.items()
                        if name in else_env and _same_value(value, else_env[name])})
            return [statement]

        if isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
            # Changed names are unknown even at the first visited iteration:
            # specialization must hold for every iteration, not only the first.
            changed = _names_written(statement)
            loop_env = {name: value for name, value in env.items() if name not in changed}
            if isinstance(statement, ast.While):
                self._record(statement, None, 'loop_condition_not_specialized')
            statement.body = self.block(statement.body, loop_env)
            if not statement.body:
                statement.body = [ast.copy_location(ast.Pass(), statement)]
            else_env = {name: value for name, value in env.items() if name not in changed}
            statement.orelse = self.block(statement.orelse, else_env)
            for name in changed:
                env.pop(name, None)
            return [statement]

        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            env.pop(statement.name, None)
            return [statement]

        if isinstance(statement, (ast.Try, ast.With, ast.AsyncWith, ast.Match)):
            return self._preserve_unsupported(statement, env)

        value_expr = getattr(statement, 'value', None)
        conditionals = [n for n in ast.walk(statement) if isinstance(n, ast.IfExp)]
        if conditionals and value_expr is not None:
            statement.value = self._fold_expression(value_expr)
            conditionals = (n for n in ast.walk(statement) if isinstance(n, ast.IfExp))

        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            # Bare annotations bind no value. Never change a known value for them.
            if isinstance(statement, ast.AnnAssign) and statement.value is None:
                return [statement]
            value = self._scalar(statement.value, env)
            for name in _names_written(statement):
                env.pop(name, None)
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                if isinstance(target, ast.Name) and value is not _UNKNOWN:
                    env[target.id] = value
        else:
            for name in _names_written(statement):
                env.pop(name, None)

        for item in conditionals:
            self._record(item, None, 'conditional_expression_not_static')
        return [statement]

    def _fold_expression(self, expression):
        # A comprehension or lambda can shadow a formal. Leave these regions
        # intact. Fold only immutable constexpr formals, visiting the live arm.
        specializer = self

        class Fold(ast.NodeTransformer):
            def visit_IfExp(self, node):
                values = specializer.expression_constants
                if any(n.id not in values for n in ast.walk(node.test) if isinstance(n, ast.Name)):
                    return node
                decision = specializer._boolean(node.test, values)
                if decision is None:
                    return node
                specializer._record(node, decision)
                return self.visit(node.body if decision else node.orelse)

            def visit_Lambda(self, node):
                return node

            visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_Lambda

        return Fold().visit(expression)

    def block(self, statements, env):
        result = []
        for statement in statements:
            replacement = self._statement(statement, env)
            result.extend(replacement)
            if replacement and isinstance(replacement[-1],
                                          (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break
        return result


def specialize(module_ast, entry_function_name, provided_args, present_pointers,
               load_api, *, copy_scope='entry', constexpr_names=()):
    """Return ``(cloned_ast, report)`` without importing or running the DSL.

    ``provided_args`` supplies scalar/None bindings and bound constexpr strings. ``present_pointers``
    supplies argument names known to reference tensors; pointer values are never
    materialized or evaluated. ``load_api`` is TA's load_semantics module (or an
    object exposing its resolve_static_scalar/resolve_static_bool_expr methods).

    Entry functions must be unique top-level synchronous functions. Only branch
    statements and expressions guarded by immutable constexpr formals in that
    function are specialized. Helpers and decorators remain
    untouched, source locations are retained, unknown paths remain in the AST.
    Loop-carried writes lose known bindings; no loop-unrolling or interprocedural
    inference is attempted. Callers must not treat ``complete`` as helper coverage.

    By default only the entry function is deeply copied; the module and its body
    list are newly allocated, while all other module nodes are shared read-only
    with the input AST. Consumers must not mutate those shared nodes. Use
    ``copy_scope='module'`` for a fully isolated copy or a controlled cost
    comparison. Both modes fix missing locations only within the copied entry.
    """
    if not isinstance(module_ast, ast.Module):
        raise TypeError('module_ast must be an ast.Module')
    if not isinstance(provided_args, Mapping):
        raise TypeError('provided_args must be a mapping')
    if isinstance(present_pointers, str):
        raise TypeError('present_pointers must be a collection of names')
    if copy_scope not in ('entry', 'module'):
        raise ValueError("copy_scope must be 'entry' or 'module'")
    entry_indices = [index for index, node in enumerate(module_ast.body)
                     if isinstance(node, ast.FunctionDef)
                     and node.name == entry_function_name]
    if len(entry_indices) != 1:
        raise ValueError('entry function must identify one top-level FunctionDef')
    entry_index = entry_indices[0]
    if copy_scope == 'module':
        clone = copy.deepcopy(module_ast)
    else:
        clone = copy.copy(module_ast)
        clone.body = list(module_ast.body)
        clone.body[entry_index] = copy.deepcopy(module_ast.body[entry_index])
    entry = clone.body[entry_index]
    constexpr_names = frozenset(constexpr_names)
    env = {name: value for name, value in provided_args.items()
           if value is None or type(value) in (bool, int, float)
           or (name in constexpr_names and type(value) is str)}
    for name in present_pointers:
        if name in provided_args and provided_args[name] is None:
            raise ValueError(f'conflicting None and present-pointer binding: {name}')
        env[name] = _PRESENT
    constants = {name: env[name] for name in constexpr_names if name in env}
    has_string_formal = any(value is None or type(value) is str for value in constants.values())
    if constants and any(isinstance(node, ast.IfExp) or (has_string_formal and _string_selector(node) is not None)
                         for node in ast.walk(entry)):
        for statement in entry.body:
            for name in _names_written(statement):
                constants.pop(name, None)
    specializer = _Specializer(load_api, entry_function_name, constants)
    helpers = {node.name for node in clone.body if isinstance(node, ast.FunctionDef)
               and node is not entry}
    specializer.report['helpers_not_specialized'] = sorted({
        node.func.id for node in ast.walk(entry)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in helpers
    })
    entry.body = specializer.block(entry.body, env)
    if not entry.body:
        entry.body = [ast.copy_location(ast.Pass(), entry)]
    specializer.report['complete'] = not specializer.report['unresolved']
    ast.fix_missing_locations(entry)
    return clone, specializer.report
