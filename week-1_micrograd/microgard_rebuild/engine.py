import math
class Value:
    def __init__(self,data,_children=(),_op=''):
        self.data=data
        self.grad=0
        self._prev=_children
        self._op=_op
        self._backward=lambda:None
    def __repr__(self):
        return f"Value(Data={self.data})"
    def __add__(self,other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data+other.data,(self,other),'+')
        def _backward(self):
            self.grad=1*out.grad
        self._backward=_backward
        return out
    def __radd__(self, other):
        return self+other
    def __mul__(self, other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data*other.data,(self,other),'*')
        def _backward(self):
            self.grad=other.data*out.grad
            other.grad=self.data*out.grad
        self._backward=_backward
        return out       
    def __rmul__(self, other):
        return self*other
    def backward(self):
        topo=[]
        visited=set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prec:
                    build_topo(child)
                topo.append(v)
        self.grad=1
        for i in reversed(topo):
            i._backward()
    def tanh(self):
        out=Value((math.exp(2*self.data)-1)/(math.exp(2*self.data)+1),(self,),'tanh')
        def _backward(self):
            self.grad=(1-out.data**2)*out.grad
        self._backward=_backward
        return out
    def exp(self):
        out=Value(math.exp(self.data),(self,),'exp')
        def _backward(self):
            self.grad=out.data*out.grad
        self._backward=_backward
        return out   
    def __pow__(self, other):
        assert isinstance(other,(float,int))
        out=Value(self.data**other,(self,other),f"**{other}")
        def _backward(self):
            self.grad=other*(self.data**(other-1))*out.grad
        self._backward=_backward
        return out   
    def __neg__(self):
        return self*-1
    def __sub__(self, other):
        return self+(-other)
    def __truediv__(self, other):
        return self*(other**-1)
    


    