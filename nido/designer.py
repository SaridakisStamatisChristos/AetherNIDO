"""Bounded numeric expression language for local mathematical problem design.

No Python eval/exec, attributes, imports, comprehensions, subscripts or
arbitrary callable lookup. All values are finite float inputs or literals.
"""
import ast
import hashlib
import json
import math
import operator
import numpy as np
from .core import Problem

FUNCS={"sin":math.sin,"cos":math.cos,"tan":math.tan,"sqrt":math.sqrt,"log":math.log,
       "exp":math.exp,"abs":abs,"min":min,"max":max}
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,
     ast.Pow:operator.pow,ast.Mod:operator.mod}
UNARY={ast.UAdd:operator.pos,ast.USub:operator.neg}

def compile_expression(source,names):
    if not isinstance(source,str) or not 1<=len(source)<=512:raise ValueError("invalid expression length")
    try:tree=ast.parse(source,mode="eval")
    except SyntaxError as exc:raise ValueError("invalid mathematical expression") from exc
    if sum(1 for _ in ast.walk(tree))>128:raise ValueError("expression too complex")
    def build(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            try:value=float(node.value)
            except OverflowError as exc:raise ValueError("invalid literal") from exc
            if not math.isfinite(value):raise ValueError("nonfinite literal")
            return lambda env:value
        if isinstance(node,ast.Name):
            if node.id in names:return lambda env:env[node.id]
            if node.id=="pi":return lambda env:math.pi
            if node.id=="e":return lambda env:math.e
        if isinstance(node,ast.BinOp) and type(node.op) in OPS:
            a,b=build(node.left),build(node.right);op=OPS[type(node.op)]
            return lambda env:op(a(env),b(env))
        if isinstance(node,ast.UnaryOp) and type(node.op) in UNARY:
            a=build(node.operand);op=UNARY[type(node.op)]
            return lambda env:op(a(env))
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUNCS and not node.keywords:
            args=[build(a) for a in node.args];fn=FUNCS[node.func.id]
            if not args or len(args)>8 or (node.func.id not in ("min","max") and len(args)!=1):raise ValueError("invalid function arity")
            if node.func.id in ("min","max") and len(args)<2:raise ValueError("min/max require >=2 arguments")
            return lambda env:fn(*(a(env) for a in args))
        raise ValueError("unsupported mathematical expression")
    f=build(tree.body)
    def run(env):
        try:value=float(f(env))
        except (ArithmeticError,ValueError,TypeError) as exc:raise ValueError("expression outside finite domain") from exc
        if not math.isfinite(value):raise ValueError("nonfinite expression")
        return value
    return run

def problem_from_spec(spec):
    if not isinstance(spec,dict) or set(spec)-{"name","variables","objectives","constraints","directions"} or not {"name","variables","objectives"}<=set(spec):
        raise ValueError("invalid mathematical problem specification")
    name=spec["name"]
    if not isinstance(name,str) or not 1<=len(name)<=80:raise ValueError("invalid problem name")
    variables=spec["variables"];objectives=spec["objectives"];constraints=spec.get("constraints",[])
    if not isinstance(variables,list) or not 1<=len(variables)<=24 or not isinstance(objectives,list) or not 2<=len(objectives)<=8 or not isinstance(constraints,list) or len(constraints)>16:
        raise ValueError("problem dimension or metric limit")
    names=[];lo=[];hi=[]
    for v in variables:
        if not isinstance(v,dict) or set(v)!={"name","lower","upper"}:raise ValueError("invalid variable")
        n=v["name"]
        if not isinstance(n,str) or not n.isidentifier() or n in names or n in FUNCS or n in ("e","pi"):
            raise ValueError("invalid or duplicate variable name")
        if type(v["lower"]) not in (int,float) or type(v["upper"]) not in (int,float):raise ValueError("numeric bounds required")
        names.append(n);lo.append(float(v["lower"]));hi.append(float(v["upper"]))
    fs=[compile_expression(o,names) for o in objectives]
    gs=[compile_expression(g,names) for g in constraints]
    def joint(x):
        env=dict(zip(names,map(float,x)))
        return [f(env) for f in fs],[g(env) for g in gs]
    revision="expression-v1:"+hashlib.sha256(json.dumps(spec,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return Problem(name,lo,hi,lambda x:joint(x)[0],len(fs),directions=tuple(spec.get("directions",())),revision=revision,joint=joint)
