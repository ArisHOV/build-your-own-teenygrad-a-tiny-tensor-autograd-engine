"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    c = 1
    for s in shape:
        c *= s
    return c

# Step 2 - argsort
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    sorted_indexes = sorted(range(len(values)), key=values.__getitem__)
    return sorted_indexes

# Step 3 - make_op_enums
from enum import Enum, auto

class UnaryOps(Enum):
    NEG = auto()
    RELU = auto()
    LOG = auto()
    EXP = auto()
    SQRT = auto()
    SIGMOID = auto()

class BinaryOps(Enum):
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    CMPLT = auto()
    MAX = auto()


class ReduceOps(Enum):
    SUM = auto()
    MAX = auto()

class MovementOps(Enum):
    RESHAPE = auto()
    EXPAND = auto()
    PERMUTE = auto()

def make_op_enums():
    # TODO: create four enum classes naming every supported operation kind
    
    return UnaryOps, BinaryOps, ReduceOps, MovementOps

# Step 4 - LazyBuffer
class LazyBuffer:
    def __init__(self, np_array):
        # TODO: wrap np_array as an ndarray and expose shape and dtype
        arr = np.asarray(np_array)
        self._np = arr
        self.shape = tuple(int(d) for d in arr.shape)
        self.dtype = arr.dtype

# Step 5 - lazybuffer_const
def const(value, shape):
    # TODO: Create a new LazyBuffer of the given shape filled with a constant value.
    arr = np.full(shape, value, dtype=np.float32)
    return LazyBuffer(arr)
LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    # TODO: return a LazyBuffer of uniform random floats in [0, 1) with given shape
    rng = np.random.default_rng(seed)
    arr = rng.random(shape, dtype=np.float32)
    return LazyBuffer(arr)

# Step 7 - lazybuffer_unary_e
def e(self, op):
    # TODO: apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)
    name = op.name
    arr = self._np
    if name == 'NEG':
        arr = -arr
    elif name == 'RELU':
        arr = np.maximum(0, arr)
    elif name == 'LOG':
        arr = np.log(arr)
    elif name == 'EXP':
        arr = np.exp(arr)
    elif name == 'SQRT':
        arr = np.sqrt(arr)
    elif name == 'SIGMOID':
        arr  = 1 / (1 + np.exp(-arr))
    else:
        raise ValueError(f"Unsupported op: {name}")
        
    return LazyBuffer(arr)


LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    # TODO: apply a binary elementwise op between two LazyBuffers, return a new LazyBuffer
    first_inp = self._np
    second_inp = other._np
    if op.name == 'ADD':
        arr = first_inp + second_inp

    elif  op.name == 'SUB':
        arr = first_inp - second_inp
    
    elif op.name == 'MUL':
        arr = first_inp * second_inp
    
    elif op.name == 'DIV':
        arr = first_inp / second_inp
    
    elif op.name == 'CMPLT':
        arr = (first_inp < second_inp).astype(first_inp.dtype)
    
    elif op.name == 'MAX':
        arr = np.maximum(first_inp, second_inp)
    
    else: raise ValueError(f"Unsupported op: {name}")

    return LazyBuffer(arr)

# Step 9 - lazybuffer_r
def r(self, op, axis):
    # TODO: reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1
    arr = self._np
    if op.name == 'SUM':
        arr = np.sum(arr, axis=axis, keepdims=True)
    elif op.name == 'MAX':
        arr = np.max(arr, axis=axis,  keepdims=True)
    else: raise ValueError(f"Unsupported op: {name}")

    
    return LazyBuffer(arr)

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    # TODO: return a new LazyBuffer with the array reshaped to new_shape
    arr = np.reshape(self._np, new_shape)
    return LazyBuffer(arr)

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    # TODO: broadcast this buffer's size-1 dims out to new_shape
    new_shape = tuple(s for s in new_shape)
    arr = np.broadcast_to(self._np, new_shape)
    return LazyBuffer(arr)

# Step 12 - lazybuffer_permute
def permute(self, order):
    # TODO: return a new LazyBuffer with axes reordered according to order
    arr = self._np.transpose(order)
    return LazyBuffer(arr)

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        # TODO: record needs_input_grad, requires_grad, and parents for backprop
        flags = [t.requires_grad for t in tensors]
        if any(f is True for f in flags):
            out = True
        elif None in flags:
            out = None
        else:
            out = False
        
        self.needs_input_grad = flags
        self.requires_grad = out
        if out:
            self.parents = tensors

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    # TODO: attach forward and backward stubs to Function that raise NotImplementedError
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"forward not implemented for {type(self).__name__}")
    
    def backward(self, *args, **kwargs):
        raise NotImplementedError(f"forward not implemented for {type(self).__name__}")
    
    Function.forward = forward
    Function.backward = backward

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    # TODO: build the Function, run forward on the input buffers, wrap in a
    # Tensor, and link out._ctx when a gradient is needed.
    ctx = cls(*tensors)
    bufs = [t.lazydata for t in tensors]
    out_buf = ctx.forward(*bufs, **kwargs)
    result = Tensor(out_buf, requires_grad=ctx.requires_grad)
    if ctx.requires_grad:
        result._ctx = ctx
    return result

# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
import numpy as np
class Neg(Function):
    def forward(self, x):
        # TODO: return a LazyBuffer holding the elementwise negation of x
        return LazyBuffer(-x._np)


    def backward(self, grad_output):
        # TODO: return the negated incoming gradient
        return LazyBuffer(grad_output._np * -1.0)

# Step 17 - Relu
class Relu(Function):
    def forward(self, x):
        # TODO: apply the rectified linear unit to lazy buffer x and cache the result
        out = x.e(UnaryOps.RELU)
        self.ret = out
        return out

    def backward(self, grad_output):
        # TODO: route the upstream gradient only through positions that were positive
        zero = LazyBuffer.const(0.0, self.ret._np.shape)
        mask = lazybuffer_binary_e(zero, BinaryOps.CMPLT, self.ret)
        return lazybuffer_binary_e(mask, BinaryOps.MUL, grad_output)

# Step 18 - Log
class Log(Function):
    def forward(self, x):
        # TODO: return the natural log of x and save x for backward
        self.x = x
        return x.e(UnaryOps.LOG)

    def backward(self, grad_output):
        # TODO: return the gradient of log with respect to its input
        dy_dx = lazybuffer_binary_e(LazyBuffer.const(1.0, self.x._np.shape), BinaryOps.DIV, self.x)
        dL_dx = lazybuffer_binary_e(dy_dx, BinaryOps.MUL, grad_output)
        return dL_dx

# Step 19 - Exp
class Exp(Function):
    def forward(self, x):
        # TODO: compute the elementwise exponential and keep what backward needs
        out = x.e(UnaryOps.EXP)
        self.out = out
        return out

    def backward(self, grad_output):
        # TODO: turn the upstream gradient into the gradient w.r.t. the input
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, self.out)

# Step 20 - Sqrt
class Sqrt(Function):
    def forward(self, x):
        # TODO: compute the elementwise square root and cache it for backward
        out = x.e(UnaryOps.SQRT)
        self.res = out
        return out

    def backward(self, grad_output):
        denom = lazybuffer_binary_e(LazyBuffer.const(2.0, self.res.shape), BinaryOps.MUL, self.res)
        num = LazyBuffer.const(1.0, self.res.shape)
        dy_dx = lazybuffer_binary_e(num, BinaryOps.DIV, denom)
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, dy_dx)

# Step 21 - Sigmoid
class Sigmoid(Function):
    def forward(self, x):
        # TODO: return the elementwise logistic activation of LazyBuffer x
        self.out = x.e(UnaryOps.SIGMOID)
        return self.out

    def backward(self, grad_output):
        # TODO: return grad_output times the sigmoid derivative
        s = lazybuffer_binary_e(LazyBuffer.const(1.0, self.out.shape), BinaryOps.SUB, self.out)
        dy_dx = lazybuffer_binary_e(self.out, BinaryOps.MUL, s)
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, dy_dx)

# Step 22 - Add
class Add(Function):
    def forward(self, x, y):
        # TODO: return the elementwise sum of LazyBuffers x and y
        return lazybuffer_binary_e(x, BinaryOps.ADD, y)

    def backward(self, grad_output):
        # TODO: route grad_output to each input that requires a gradient
        dL_dx = None 
        dL_dy = None
        if self.needs_input_grad[0]:
            dL_dx = grad_output
        
        if self.needs_input_grad[1]:
            dL_dy = grad_output
            
        return (dL_dx, dL_dy)

# Step 23 - Sub
class Sub(Function):
    def forward(self, x, y):
        # TODO: return the elementwise difference x - y as a LazyBuffer
        return lazybuffer_binary_e(x, BinaryOps.SUB, y)

    def backward(self, grad_output):
        # TODO: return gradients for x and y (None where grad is not needed)
        dL_dx = None
        dL_dy = None
        if self.needs_input_grad[0]:
            dL_dx = grad_output
        
        if self.needs_input_grad[1]:
            dL_dy = grad_output.e(UnaryOps.NEG)
        
        return (dL_dx, dL_dy)

# Step 24 - Mul
class Mul(Function):
    def forward(self, x, y):
        # TODO: compute the elementwise product and save what backward needs
        res = lazybuffer_binary_e(x,BinaryOps.MUL,y)
        self.ctx = (x, y)
        return res

    def backward(self, grad_output):
        # TODO: return the gradient w.r.t. each input (None if not needed)
        dL_dx = None
        dL_dy = None
        x, y = self.ctx

        if self.needs_input_grad[0]:
            dL_dx = lazybuffer_binary_e(y, BinaryOps.MUL, grad_output)
        
        if self.needs_input_grad[1]:
             dL_dy = lazybuffer_binary_e(x, BinaryOps.MUL, grad_output)
            
        return (dL_dx, dL_dy)

# Step 25 - Div
class Div(Function):
    def forward(self, x, y):
        # TODO: divide LazyBuffer x by y and cache inputs for backward
        self.x = x
        self.y = y
        out = x._np / y._np
        return LazyBuffer(out)


    def backward(self, grad_output):
        # TODO: return gradients w.r.t. x and y via the quotient rule
        dL_dx = None
        dL_dy = None

        if self.needs_input_grad[0]:
            dL_dx = LazyBuffer((1 / self.y._np) * grad_output._np)
        
        if self.needs_input_grad[1]:
            dL_dy = LazyBuffer(-(self.x._np / np.square(self.y._np)) * grad_output._np)
        
        return (dL_dx, dL_dy)

# Step 26 - sum_function_forward
class Sum(Function):
    def forward(self, x, axis):
        # TODO: Reduce x with ReduceOps.SUM over axis (keepdims) and cache shape/axis.
        self.input_shape = x.shape
        self.axis =axis
        return LazyBuffer(x._np.sum(axis=axis, keepdims=True))
    
    def backward(self, grad_output):
        # TODO: broadcast the summed gradient back to the original input shape
        g = grad_output._np
        g = np.broadcast_to(g, self.input_shape)
        g = np.ascontiguousarray(g)
        return LazyBuffer(g)

# Step 27 - sum_function_backward
def backward(self, grad_output):
    # TODO: broadcast the summed gradient back to the original input shape
    g = grad_output._np
    g = np.broadcast_to(g, self.input_shape)
    g = np.ascontiguousarray(g)
    return LazyBuffer(g)

# Step 28 - max_function_forward
class Max(Function):
    def forward(self, x, axis):
        # TODO: reduce x with the MAX reduce op along axis and cache for backward
        out = np.max(x._np, axis=axis,  keepdims=True)
        self.x = x
        self.ret = LazyBuffer(out)
        self.axis = axis
        return self.ret

# Step 29 - max_function_backward
def backward(self, grad_output):
    # TODO: route grad_output back to the input elements that were the maximum
    ret = expand(self.ret, self.x.shape)
    ones_tensor = LazyBuffer(np.ones(self.x.shape))
    mask = lazybuffer_binary_e(self.x, BinaryOps.CMPLT, ret)
    max_is_1s = lazybuffer_binary_e(ones_tensor, BinaryOps.SUB, mask)
    s_sum = r(max_is_1s, ReduceOps.SUM, self.axis)
    mask = lazybuffer_binary_e(max_is_1s, BinaryOps.DIV, s_sum)
    return  lazybuffer_binary_e(mask, BinaryOps.MUL, expand(grad_output, self.x.shape))


Max.backward = backward

# Step 30 - Reshape
class Reshape(Function):
    def forward(self, x, shape):
        # TODO: cache the input shape and return x reshaped to shape
        self.input_shape = x.shape
        return LazyBuffer(np.reshape(x._np, shape))

    def backward(self, grad_output):
        # TODO: reshape the gradient back to the cached input shape
         return LazyBuffer(np.reshape(grad_output._np, self.input_shape))

# Step 31 - expand_function_forward
def expand_function_forward(ctx, x, shape):
    # TODO: cache x.shape on ctx, then broadcast x to the target shape
    ctx.input_shape = x.shape
    new_shape = tuple(s for s in shape)
    arr = np.broadcast_to(x._np, new_shape)
    return LazyBuffer(arr)

# Step 32 - expand_function_backward
def expand_function_backward(ctx, grad_output):
    # TODO: Sum grad_output over the broadcast axes back to ctx.input_shape...
    input_shape = ctx.input_shape
    grad_shape = grad_output.shape
    axes = tuple(i for i in range(len(input_shape))
            if input_shape[i] == 1 and grad_shape[i] != 1)
    return r(grad_output, ReduceOps.SUM, axes)

# Step 33 - permute_function_forward_backward
def permute_function_forward_backward():
    # TODO: return (forward, backward); forward reorders axes, backward inverts the order
    def forward(ctx, x, order):
        ctx.order = order
        return permute(x, order)
    
    def backward(ctx, grad_output):
        order = ctx.order
        return permute(grad_output, argsort(order))
    
    return forward, backward

# Step 34 - Tensor
class Tensor:
    def __init__(self, data, requires_grad=False, _ctx=None):
        # TODO: wrap data in a LazyBuffer and store grad/ctx bookkeeping
        self.data = data
        self.requires_grad = requires_grad
        self.grad = None
        self._ctx = _ctx

    @property
    def data(self):
        # TODO: return the underlying LazyBuffer
        return self.lazydata

    @data.setter
    def data(self, value):
        # TODO: replace the underlying LazyBuffer
        if isinstance(value, Tensor):
            self.lazydata = value.lazydata
        elif isinstance(value, LazyBuffer):
            self.lazydata = value
        else:
            self.lazydata = LazyBuffer(np.asarray(value, dtype=np.float32))

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    def numpy(self):
        return self.data._np

# Step 35 - tensor_from_data
def tensor_from_data(data, requires_grad=False):
    # TODO: wrap a number, list, or numpy array in a LazyBuffer held by a Tensor
    return Tensor(data, requires_grad)

# Step 36 - tensor_creation_helpers
def tensor_creation_helpers():
    # TODO: return (zeros_fn, ones_fn, full_fn) building constant-filled Tensors
    def zeros_fn(shape):
        arr = np.zeros(shape)
        return Tensor(arr)
    
    def ones_fn(shape):
        arr = np.ones(shape)
        return Tensor(arr)
    
    def full_fn(shape, fill_value):
        arr = np.full(shape, fill_value)
        return Tensor(arr)
        
    return zeros_fn, ones_fn, full_fn

# Step 37 - tensor_randn
def tensor_randn(shape, seed=None, requires_grad=False):
    # TODO: Create a Tensor of standard-normal samples for the given shape.
    shape = tuple(s for s in shape)
    rng = np.random.RandomState(seed)
    u = rng.rand(2, *shape)

    u1, u2 = u[0], u[1]

    u1 = u1.clip(min=1e-12)

    z = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)

    return Tensor(z, requires_grad)

# Step 38 - build_topological_order
def build_topological_order(tensor):
    # TODO: DFS over each node's _ctx.parents, append a node after its parents
    order = []
    visited = set()
    def dfs(node):
        visited.add(id(node))
        if node._ctx is not None:
            for p in node._ctx.parents:
                 if id(p) not in visited:
                    dfs(p)
        
        order.append(node)

    
    dfs(tensor)
    return order

# Step 39 - tensor_backward
def tensor_backward(tensor):
    # TODO: seed root grad with ones, run each backward in reverse topo order
    tensor.grad = Tensor(LazyBuffer(np.ones(tensor.shape, dtype=np.float32)))
    order = build_topological_order(tensor)
    for node in order[::-1]:
        if node._ctx is None or node.grad is None:
            continue
        
        grads = node._ctx.backward(node.grad.data)

        if not isinstance(grads, tuple):
            grads = (grads,)
        
        for parent, g in zip(node._ctx.parents, grads):

            if (g is None) or (not parent.requires_grad):
                continue
            
            if parent.grad is None:
                parent.grad = Tensor(g)
            else:
                parent.grad = Tensor(LazyBuffer(parent.grad.data._np + g._np))

# Step 40 - bind_unary_tensor_methods
def function_apply(FunctionCls, *tensors, **kwargs):
  return FunctionCls.apply(*tensors, **kwargs)

def _make(F):
    def method(t):
        return function_apply(F, t)
    return method

def bind_unary_tensor_methods():
    # TODO: map neg/relu/log/exp/sqrt/sigmoid names to callables using function_apply
    methods = {
    name: _make(cls)
    for name, cls in [
        ('neg', Neg),
        ('relu', Relu),
        ('log', Log),
        ('exp', Exp),
        ('sqrt', Sqrt),
        ('sigmoid', Sigmoid),
    ]}

    return methods

# Step 41 - broadcasted
def broadcasted(x, y):
    Expand = type('Expand', (Function,), {
        'forward': expand_function_forward,
        'backward': expand_function_backward,
    })

    target_shape = np.broadcast_shapes(x.shape, y.shape)

    def align(t):
        padded_shape = (
            (1,) * (len(target_shape) - len(t.shape)) + t.shape
        )

        if t.shape != padded_shape:
            t = Reshape.apply(t, shape=padded_shape)

        if t.shape != target_shape:
            t = Expand.apply(t, shape=target_shape)

        return t

    return align(x), align(y)

# Step 42 - bind_binary_tensor_methods
def bind_binary_tensor_methods():
    # TODO: attach broadcasting add/sub/mul/div methods onto the Tensor class
    def add(self, other):
        x, y = broadcasted(self, other)
        return Add.apply(x, y)
    
    Tensor.add = add
    Tensor.__add__ = add

    def sub(self, other):
        x, y = broadcasted(self, other)
        return Sub.apply(x, y)
    
    Tensor.sub = sub
    Tensor.__sub__ = sub


    def mul(self, other):
        x, y = broadcasted(self, other)
        return Mul.apply(x, y)

    Tensor.mul = mul
    Tensor.__mul__ = mul

    def div(self, other):
        x, y = broadcasted(self, other)
        return Div.apply(x, y)
    
    Tensor.div = div
    Tensor.__truediv__ = div

bind_binary_tensor_methods()

# Step 43 - bind_movement_tensor_methods
def bind_movement_tensor_methods():
  Expand = type(
      'Expand',
      (Function,),
      {
          'forward': expand_function_forward,
          'backward': expand_function_backward,
      },
  )

  permute_fwd, permute_bwd = permute_function_forward_backward()
  Permute = type(
      'Permute',
      (Function,),
      {
          'forward': permute_fwd,
          'backward': permute_bwd,
      },
  )

  def _parse_arg(args):
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
      return tuple(args[0])
    return tuple(args)

  def reshape(self, *args):
    return Reshape.apply(self, shape=_parse_arg(args))

  def expand(self, *args):
    return Expand.apply(self, shape=_parse_arg(args))

  def permute(self, *args):
    return Permute.apply(self, order=_parse_arg(args))

  return {
      'reshape': reshape,
      'expand': expand,
      'permute': permute,
  }

m = bind_movement_tensor_methods()

Tensor.reshape = m['reshape']
Tensor.expand = m['expand']
Tensor.permute = m['permute']

# Step 44 - bind_reduce_tensor_methods
def bind_reduce_tensor_methods():

  def _axes(ndim, axis):
    if axis is None:
        return tuple(range(ndim))
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    out = []
    for a in axes:
        if not -ndim <= a < ndim:
            raise IndexError(
                f"axis {a} is out of bounds for tensor of dimension {ndim}"
            )
        out.append(a % ndim)
    return tuple(out)

  def _reduce(cls, self, axis=None, keepdim=False):
    ndim = len(self.shape)
    axes = _axes(ndim, axis)
    out = cls.apply(self, axis=axes)
    if not keepdim:
      new_shape = tuple(s for i, s in enumerate(self.shape) if i not in axes)
      out = out.reshape(new_shape)
    return out

  def sum(self, axis=None, keepdim=False):
    return _reduce(Sum, self, axis=axis, keepdim=keepdim)

  def max(self, axis=None, keepdim=False):
    return _reduce(Max, self, axis=axis, keepdim=keepdim)

  Tensor.sum = sum
  Tensor.max = max
  
bind_reduce_tensor_methods()

# Step 45 - tensor_mean
def tensor_mean(x, axis=None, keepdim=False):
  out = x.sum(axis=axis, keepdim=keepdim)
  if axis is None:
    count = 1
    for s in x.shape:
      count *= s
  else:
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    ndim = len(x.shape)
    count = 1
    for a in axes:
      count *= x.shape[a % ndim]

  denom = Tensor(np.full(out.shape, count, dtype=np.float32))
  return out / denom

# Step 46 - tensor_transpose
def tensor_transpose(x, ax1=-2, ax2=-1):
    # TODO: swap axes ax1 and ax2 of tensor x using a permutation
    shape = x.shape
    ndim = len(shape)
    ax1 = ax1 % ndim
    ax2 = ax2 % ndim
    axes = list(range(ndim))
    axes[ax1] = ax2
    axes[ax2] = ax1
    return x.permute(axes)

# Step 47 - tensor_matmul_2d
def tensor_matmul_2d(a, b):
  M, K = a.shape
  K2, N = b.shape
  assert K == K2, f"Inner dimensions must match: {a.shape} vs {b.shape}"

  a_exp = a.reshape(M, K, 1).expand(M, K, N)
  b_exp = b.reshape(1, K, N).expand(M, K, N)
  return (a_exp * b_exp).sum(axis=1, keepdim=False)

# Step 48 - tensor_softmax
def tensor_softmax(x, axis=-1):
    # TODO: turn logits into a probability distribution along the given axis
    unary_tensor_methods = bind_unary_tensor_methods()
    
    m = x.max(axis=axis, keepdim=True)

    e = unary_tensor_methods['exp'](x - m)

    out = e / e.sum(axis=axis, keepdim=True)

    return out

# Step 49 - tensor_log_softmax
def tensor_log_softmax(x, axis=-1):
  unary_tensor_methods = bind_unary_tensor_methods()
  m = x.max(axis=axis, keepdim=True)
  shifted = x - m
  e = unary_tensor_methods['exp'](shifted)
  lse = unary_tensor_methods['log'](e.sum(axis=axis, keepdim=True))
  return shifted - lse

# Step 50 - sparse_categorical_cross_entropy
def tensor_log_softmax(x, axis=-1):
  unary_tensor_methods = bind_unary_tensor_methods()
  m = x.max(axis=axis, keepdim=True)
  shifted = x - m
  e = unary_tensor_methods['exp'](shifted)
  lse = unary_tensor_methods['log'](e.sum(axis=axis, keepdim=True))
  return shifted - lse

def sparse_categorical_cross_entropy(logits, labels):
  if not isinstance(logits, Tensor):
    logits = Tensor(LazyBuffer(np.asarray(logits, dtype=np.float32)))

  log_probs = tensor_log_softmax(logits, axis=-1)
  N, C = log_probs.shape
  dtype = log_probs.lazydata._np.dtype

  if isinstance(labels, Tensor):
    labels_arr = labels.lazydata._np
  elif hasattr(labels, '_np'):
    labels_arr = labels._np
  else:
    labels_arr = np.asarray(labels)
  labels_arr = labels_arr.astype(np.int64).reshape(-1)

  one_hot_np = np.zeros((N, C), dtype=dtype)
  one_hot_np[np.arange(N), labels_arr] = 1.0
  one_hot = Tensor(LazyBuffer(one_hot_np), requires_grad=False)

  picked_sum = (log_probs * one_hot).sum(axis=-1)
  denom = Tensor(
      LazyBuffer(np.full(picked_sum.shape, -float(N), dtype=dtype)),
      requires_grad=False,
  )
  return (picked_sum / denom).sum()

# Step 51 - Linear
class Linear:

  def __init__(self, in_features, out_features, seed=None):
    w = tensor_randn((in_features, out_features), seed=seed)
    scale = (2.0 / in_features) ** 0.5
    self.weight = Tensor(
        LazyBuffer(w.lazydata._np * scale), requires_grad=True
    )
    self.bias = Tensor(
        LazyBuffer(np.zeros((out_features,), dtype=w.lazydata._np.dtype)),
        requires_grad=True,
    )

  def __call__(self, x):
    out = tensor_matmul_2d(x, self.weight)
    b_exp = self.bias.reshape(1, *self.bias.shape).expand(out.shape)
    return out + b_exp

  def parameters(self):
    return [self.weight, self.bias]

# Step 52 - MLP
class MLP:
    """Two-layer MLP: Linear -> relu -> Linear."""
    def __init__(self, in_features, hidden, out_features, seed=None):
        # TODO: build two Linear layers (in->hidden, hidden->out)
        self.l1 = Linear(in_features, hidden, seed=seed)
        self.l2 = Linear(hidden, out_features, seed=seed)

        self.relu = bind_unary_tensor_methods()['relu']

    def __call__(self, x):
        # TODO: apply first layer, relu, then second layer
        return self.l2(self.relu(self.l1(x)))

    def parameters(self):
        # TODO: return combined parameter list of both layers
        return self.l1.parameters() + self.l2.parameters()

# Step 53 - sgd_step
def sgd_step(parameters, learning_rate):
  for tensor in parameters:
    if tensor.grad is not None:
      g_buf = (
          tensor.grad.lazydata
          if hasattr(tensor.grad, 'lazydata')
          else tensor.grad.data
      )
      w_buf = tensor.lazydata if hasattr(tensor, 'lazydata') else tensor.data
      new_weight = w_buf._np - learning_rate * g_buf._np
      tensor.lazydata = LazyBuffer(new_weight)
      if hasattr(tensor, 'data'):
        tensor.data = tensor.lazydata

# Step 54 - zero_grad
def zero_grad(parameters):
    # TODO: reset each parameter's .grad to None before the next backward pass
    for p in parameters:
        p.grad = None    
    return None

# Step 55 - make_toy_digit_dataset
def make_toy_digit_dataset(num_samples, seed=0):
  prototypes = np.fromstring(
      "0 1 0 1 0 1 0 1 0  1 1 1 0 1 0 1 1 1  1 0 1 1 1 1 1 0 1",
      sep=" ",
      dtype=np.float32,
  ).reshape(3, 9)

  rng = np.random.RandomState(seed)
  y = rng.randint(0, 3, size=(num_samples,))
  noise = rng.randn(num_samples, 9).astype(np.float32) * 0.1
  X = (prototypes[y] + noise).astype(np.float32)
  y = y.astype(np.int64)

  return X, y

# Step 56 - accuracy
def accuracy(logits, labels):
  if hasattr(logits, 'numpy'):
    logits_arr = logits.numpy()
  elif hasattr(logits, 'lazydata'):
    logits_arr = logits.lazydata._np
  else:
    logits_arr = np.asarray(logits)

  if hasattr(labels, 'numpy'):
    labels_arr = labels.numpy()
  elif hasattr(labels, 'lazydata'):
    labels_arr = labels.lazydata._np
  else:
    labels_arr = np.asarray(labels)

  preds = np.argmax(logits_arr, axis=-1)
  labels_arr = labels_arr.astype(np.int64).reshape(-1)
  return float(np.mean(preds == labels_arr))

# Step 57 - train_mlp
import numpy as np


def train_mlp(X, y, epochs=50, learning_rate=0.1, hidden=16, seed=0):
  m = bind_movement_tensor_methods()
  Tensor.reshape = m['reshape']
  Tensor.expand = m['expand']
  Tensor.permute = m['permute']
  bind_binary_tensor_methods()
  bind_reduce_tensor_methods()
  Tensor.backward = tensor_backward

  if not isinstance(X, Tensor):
    X_np = np.asarray(X, dtype=np.float64)
    x_tensor = Tensor(LazyBuffer(X_np), requires_grad=False)
  else:
    x_tensor = X
    X_np = X.lazydata._np

  y_np = (
      y.lazydata._np
      if isinstance(y, Tensor)
      else (y._np if hasattr(y, '_np') else np.asarray(y))
  )
  y_np = y_np.astype(np.int64).reshape(-1)

  _, in_features = X_np.shape
  out_features = int(y_np.max()) + 1

  model = MLP(in_features, hidden, out_features, seed=seed)
  params = model.parameters()
  loss_history = []

  for _ in range(epochs):
    zero_grad(params)
    logits = model(x_tensor)
    loss = sparse_categorical_cross_entropy(logits, y_np)
    loss_history.append(float(loss.numpy()))
    tensor_backward(loss)
    if len(loss_history) <= 2:
      def arr(t):
        return t.lazydata._np

      # Independent NumPy forward pass
      pre = X_np @ arr(model.l1.weight) + arr(model.l1.bias)
      h = np.maximum(pre, 0)
      z = h @ arr(model.l2.weight) + arr(model.l2.bias)
      shifted = z - z.max(axis=1, keepdims=True)
      lp = shifted - np.log(
          np.exp(shifted).sum(axis=1, keepdims=True)
      )

      # Independent NumPy backward pass
      dz = np.exp(lp)
      dz[np.arange(len(y_np)), y_np] -= 1
      dz /= len(y_np)
      dpre = (dz @ arr(model.l2.weight).T) * (pre > 0)

      checks = [
          ("logits_grad", logits, dz),
          ("W1_grad", model.l1.weight, X_np.T @ dpre),
          ("b1_grad", model.l1.bias, dpre.sum(axis=0)),
          ("W2_grad", model.l2.weight, h.T @ dz),
          ("b2_grad", model.l2.bias, dz.sum(axis=0)),
      ]

      errors = {
          "epoch": len(loss_history),
          "forward": float(np.max(np.abs(arr(logits) - z))),
      }
      for name, t, expected in checks:
        errors[name] = (
            None if t.grad is None
            else float(np.max(np.abs(arr(t.grad) - expected)))
        )
      print(errors)
    sgd_step(params, learning_rate)

  return model, loss_history

# Step 58 - evaluate_mlp (not yet solved)
# TODO: implement

