import torch
from torch import nn,optim
import time
#It creates an MLP with input as 3 and the output as[4,4,1] with Tanh as the non linear function.
n=nn.Sequential(nn.Linear(3,16),
                nn.ReLU(),
                nn.Linear(16,16),
                nn.ReLU(),
                nn.Linear(16,1),
                nn.ReLU()
                ) #MLP(3,[4,4,1])
# assert sum((p.numel() for p in n.parameters()))==41 #len(n.parameters==41)
optimizer=optim.SGD(n.parameters(),lr=0.01)
x=torch.tensor([
  [2.0, 3.0, -1.0],
  [3.0, -1.0, 0.5],
  [0.5, 1.0, 1.0],
  [1.0, 1.0, -1.0],
])
y=torch.tensor([1.0, -1.0, -1.0, 1.0],dtype=torch.float64)
print(y)
v=n(x)

loss=((v.T-y)**2).sum() #sum(((v-y)**2 for v,y in xs,out))
print(loss)
optimizer.zero_grad() #n.zero_gradient()
loss.backward() # same as train.py
print(loss.item())
no=0
start=time.perf_counter()
while loss.item()>0.01:
    v=n(x)
    optimizer.zero_grad()
    loss=((v.T-y)**2).sum()
    loss.backward()
    optimizer.step()        #for p in n.parameters():
                                #p.data+= -0.1 * p.grad
    # print(loss)
    no+=1
print(time.perf_counter()-start)
print(no)
assert (v.T*y>0).all()