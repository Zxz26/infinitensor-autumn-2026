"""Process-local adapters for NineToothed 0.26 on Hygon Triton 3.1.0.

1. Enables literal arange/program_id in NineToothed SSA frontend.
2. Replaces upstream `_EXP_INPUT` boolean `or` with `if/elif` so Triton 3.1.0
   compiles exp() cleanly without modifying tracked NineToothed sources.
"""

import ast

import ninetoothed.backends.emitters.ssa as emitter
import ninetoothed.backends.emitters.triton as backend
import ninetoothed.frontend.python as frontend
import ninetoothed.ir.operations as operations
import ninetoothed.ir.ssa as ssa

_PATCHED_EXP_INPUT = """
@triton.jit
def _nt_exp_input(value):
    tensor_value = _nt_cast_like(value, value)
    if tensor_value.dtype == tl.float16:
        return tensor_value.to(tl.float32)
    elif tensor_value.dtype == tl.bfloat16:
        return tensor_value.to(tl.float32)
    return tensor_value
"""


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
        operands = tuple(
            self._lower_expr(arg, output, env).name for arg in node.args
        )
        return self._emit(
            output,
            "call." + name,
            operands=operands,
            attrs=attrs,
            result_type=result,
        )

    def verify(operation, types, *args, **kwargs):
        if operation.opcode not in {"call.arange", "call.program_id"}:
            return original_verify(operation, types, *args, **kwargs)
        expected = 2 if operation.opcode == "call.arange" else 1
        if len(operation.operands) != expected:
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
    backend._EXP_INPUT = _PATCHED_EXP_INPUT
