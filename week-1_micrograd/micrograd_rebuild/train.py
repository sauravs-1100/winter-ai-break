from nn import Neuron,Layer,MLP
from engine_v2 import Value
import time
xs = [
  [2.0, 3.0, -1.0],
  [3.0, -1.0, 0.5],
  [0.5, 1.0, 1.0],
  [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0] # desired targets
n=MLP(3,[4,4,1])
assert len(n.parameters())==41
yout=[n(x) for x in xs]
loss=sum([(youti-Value(ysi))**2 for youti,ysi in zip(yout,ys)])
print(loss)
no=0
start=time.perf_counter()
while loss.data>0.01:
    yout=[n(x) for x in xs]
    loss=sum([(youti-Value(ysi))**2 for youti,ysi in zip(yout,ys)])
    n.zero_gradient()
    loss.backward()
    for p in n.parameters():
        p.data+= -0.1 * p.grad
    no+=1
print(time.perf_counter()-start)
print(no)
for yout1,ys1 in zip(yout,ys):
    assert (yout1*ys1).data>0