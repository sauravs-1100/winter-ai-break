from engine_v2 import Value
import random

class Neuron:
    def __init__(self,nin):
        self.w=[random.uniform(-1,1) for i in range(nin)]
        self.b=random.uniform(-1,1)
    def __repr__(self,x):
        act=sum((xi*wi for xi,wi in zip(x,self.w)),self.b)
        out=act.tanh()
        return out
    def parameters(self):
        return [self.b]+self.w
class Layer:
    def __init__(self,nin,nout):
        self.neurons=[Neuron(nin) for i in range(nout)]
    def parameters(self):
        return [p for i in self.neurons for p in i.parameters()]
class MLP:
    def __init__(self,nin,nouts):
        size=[nin]+nouts
        self.layers=[Layer(size[i],size[i+1]) for i in range(len(nouts))]
    def parameters(self):
        return [p for i in self.layers for p in i.parameters()]
    
a=MLP(3, [4, 4, 1])
print(len(a.parameters()))

        
