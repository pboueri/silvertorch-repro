"""Value Model: multi-task score aggregation.

The Value Model is a *translation layer* that maps per-task predictions (e.g.
``like``, ``share``, ``comment`` — here ``engage``/``love``) into a single
composite "expected value" score via a user-defined formula. The paper parses
formulas into an AST and evaluates them in parallel across items; we do the same
with a safe arithmetic evaluator over tensors, so changing business weights is a
config change, not a code change.
"""

from __future__ import annotations

import ast
import operator

import torch

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
# A few elementwise helpers allowed in formulas.
_FUNCS = {
    "min": torch.minimum,
    "max": torch.maximum,
    "sigmoid": torch.sigmoid,
    "relu": torch.relu,
}


class ValueModel:
    def __init__(self, formula: str):
        self.formula = formula
        self._tree = ast.parse(formula, mode="eval").body
        self.referenced_tasks = sorted(self._collect_names(self._tree))

    def _collect_names(self, node: ast.AST) -> set[str]:
        names: set[str] = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and n.id not in _FUNCS:
                names.add(n.id)
        return names

    def aggregate(self, task_scores: dict[str, torch.Tensor]) -> torch.Tensor:
        """Evaluate the formula over a dict of per-task score tensors."""
        return self._eval(self._tree, task_scores)

    def _eval(self, node: ast.AST, env: dict[str, torch.Tensor]):
        if isinstance(node, ast.BinOp):
            return _BIN_OPS[type(node.op)](
                self._eval(node.left, env), self._eval(node.right, env)
            )
        if isinstance(node, ast.UnaryOp):
            return _UNARY_OPS[type(node.op)](self._eval(node.operand, env))
        if isinstance(node, ast.Call):
            fn = _FUNCS[node.func.id]  # type: ignore[attr-defined]
            return fn(*[self._eval(a, env) for a in node.args])
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise KeyError(f"Value Model references unknown task '{node.id}'")
            return env[node.id]
        raise ValueError(f"Unsupported expression in value model: {ast.dump(node)}")
