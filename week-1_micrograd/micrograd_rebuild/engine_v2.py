import math
class Value:
    def __init__(self,data,_childrem,_op):
        self.data=data
        self.grad=0
        self._prev=_childrem
        self._op=_op
        self._backward=lambda:None
    def __repr__(self):
        return f"Value(Data={self.data})"
    def __add__(self,other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data+other.data,(self,other),'+')
        def _backward():
            self.grad=1*out.grad
            other.grad=1*out.grad
        out._backward=_backward
        return out
    def __radd__(self, other):
        return self+other
    def __mul__(self, other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data*other.data,(self,other),'*')
        def _backward():
            self.grad=other.data*out.grad
            other.grad=self.data*out.grad
        out._backward=_backward
        return out
    def __rmull__(self, other):
        return self*other
    def tanh(self):
        n=math.exp(2*self.data)
        out=Value((n-1)/(n+1),(self,),'tanh')
        def _backward():
            self.grad=(1-out.data**2)*out.grad
        out._backward=_backward
        return out
    def backward(self):
        topo=[]
        visited=set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(v)
                topo.append(v)
        self.grad=1
        build_topo(self)
        for i in reversed(topo):
            i._backward()
            

