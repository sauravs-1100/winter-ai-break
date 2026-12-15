from sklearn.datasets import make_moons
from nn import Neuron,Layer,MLP
from engine_v2 import Value
x,y=make_moons(n_samples=100,noise=0.1,random_state=1)
y=2*y-1
xs=x.tolist()
ys=y.tolist()
n=MLP(2,[16,16,1])
yout=[n(x) for x in xs]
loss=sum([(youti-Value(ysi))**2 for youti,ysi in zip(yout,ys)])
print(loss)
no=0
for i in range(100):
    yout=[n(x) for x in xs]
    loss=sum([(youti-Value(ysi))**2 for youti,ysi in zip(yout,ys)])
    print(loss)
    n.zero_gradient()
    loss.backward()
    for p in n.parameters():
        p.data+= -0.05 * p.grad

for i,j in zip(yout,ys):
    if (i*j).data>0:
        no+=1
print(no/100)
