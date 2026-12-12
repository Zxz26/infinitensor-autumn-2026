"""Process-local adapters for literal arange/program_id on NineToothed 0.26."""

import ast

import ninetoothed.backends.emitters.ssa as emitter
import ninetoothed.backends.emitters.triton as backend
import ninetoothed.frontend.python as frontend
import ninetoothed.ir.operations as operations
import ninetoothed.ir.ssa as ssa


def install():
    original_lower = frontend._ApplicationSSABuilder._lower_call
    original_verify = operations.verify_operation_types
    original_render = emitter._render_unchecked_scalar_expr
    original_call = backend.TritonTarget.call

    def lower(self, node, output, env):
        name = frontend._call_leaf_name(node.func)
        if name not in {"arange", "program_id"}:
            return original_lower(self, node, output, env)
        values = [ast.literal_eval(arg) for arg in node.args]
        attrs = {"callee": frontend._unparse(node.func)}
        if name == "arange":
            extent = values[1] - values[0]
            attrs["extent"] = extent
            result = ssa.Type(kind="tensor", shape=(str(extent),), dtype="int32")
        else:
            result = ssa.Type(kind="scalar", dtype="int32")
        operands = tuple(self._lower_expr(arg, output, env).name for arg in node.args)
        return self._emit(
            output, "call." + name, operands=operands, attrs=attrs, result_type=result
        )

    def verify(operation, types, *args, **kwargs):
        if operation.opcode not in {"call.arange", "call.program_id"}:
            return original_verify(operation, types, *args, **kwargs)
        count = 2 if operation.opcode == "call.arange" else 1
        if len(operation.operands) != count:
            raise ValueError(operation.opcode)

    def render(op, args, context):
        if op.opcode in {"call.arange", "call.program_id"}:
            args = tuple(
                context.target.literal(context.operations[arg].attrs["value"])
                for arg in op.operands
            )
        return original_render(op, args, context)

    def call(self, name, args):
        if name in {"arange", "program_id"}:
            return f"tl.{name}({', '.join(args)})"
        return original_call(self, name, args)

    frontend._ApplicationSSABuilder._lower_call = lower
    operations.verify_operation_types = verify
    emitter._render_unchecked_scalar_expr = render
    backend.TritonTarget.call = call
