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


    