from engine_v2 import Value
import random

class Neuron:
    def __init__(self,nin):
        self.w=[Value(random.uniform(-1,1)) for i in range(nin)]
        self.b=Value(random.uniform(-1,1))
    def __call__(self,x):
        act=sum((wi*xi for xi,wi in zip(x,self.w)),self.b)
        out=act.tanh()
        return out
    def parameters(self):
        return self.w+[self.b]
class Layer:
    def __init__(self,nin,nout):
        self.neurons=[Neuron(nin) for i in range(nout)]
    def __call__(self,x):
        a=[n(x) for n in self.neurons]
        return a[0] if len(a)==1 else a
        
    def parameters(self):
        return [p for i in self.neurons for p in i.parameters()]
class MLP:
    def __init__(self,nin,nouts):
        size=[nin]+nouts
        self.layers=[Layer(size[i],size[i+1]) for i in range(len(nouts))]

    def __call__(self,x):
        for layer in self.layers:
            x=layer(x)
        return x
    def parameters(self):
        return [p for i in self.layers for p in i.parameters()]
    def zero_gradient(self):
        for i in self.parameters():
            i.grad=0
    


        
