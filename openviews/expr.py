"""Expressões de séries: log(x), d(x), dlog(x), x(-1), x^2, x*z ... sem usar eval()."""
import ast
import operator

import numpy as np
import pandas as pd

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_FUNCS = {"log": np.log, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs,
          "d": lambda s: s.diff(), "dlog": lambda s: np.log(s).diff()}


def evaluate(text, df):
    try:
        tree = ast.parse(text.lower().replace("^", "**"), mode="eval")
    except SyntaxError:
        raise ValueError(f"Não entendi a expressão: {text}")

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in df.columns:
                raise ValueError(f"Série não encontrada: {node.id}")
            return df[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            name = node.func.id
            if name in df.columns:  # defasagem: x(-1)
                lag = walk(node.args[0])
                if not isinstance(lag, float) or lag != int(lag):
                    raise ValueError("A defasagem precisa ser um inteiro, como x(-1).")
                return df[name].shift(-int(lag))
            if name in _FUNCS:
                value = walk(node.args[0])
                if not isinstance(value, pd.Series):
                    value = pd.Series(value, index=df.index)
                return _FUNCS[name](value)
        raise ValueError(f"Expressão não suportada: {text}")

    with np.errstate(all="ignore"):
        result = walk(tree.body)
    if not isinstance(result, pd.Series):
        result = pd.Series(result, index=df.index)
    return result.replace([np.inf, -np.inf], np.nan).astype(float)


def split_terms(line):
    """Separa por espaços, ignorando os que estão dentro de parênteses."""
    terms, current, depth = [], "", 0
    for ch in line:
        depth += (ch == "(") - (ch == ")")
        if ch.isspace() and depth == 0:
            if current:
                terms.append(current)
            current = ""
        else:
            current += ch
    if current:
        terms.append(current)
    return terms
