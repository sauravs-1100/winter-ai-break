import torch
x1=torch.tensor([1],dtype=torch.float64,requires_grad=True)
x2=torch.tensor([-2],dtype=torch.float64,requires_grad=True)
w1=torch.tensor([0.5],dtype=torch.float64,requires_grad=True)
w2=torch.tensor([0.25],dtype=torch.float64,requires_grad=True)
b=torch.tensor([0.5],dtype=torch.float64,requires_grad=True)
n=x2*w2+x1*w1+b
o=torch.tanh(n)
o.backward()
paper = {'x1':0.393231795 , 'x2': 0.1966158975, 'w1': 0.78646359, 'w2': -1.57292718, 'b': 0.78646359}   # hand values
for name, v in [('x1',x1),('x2',x2),('w1',w1),('w2',w2),('b',b)]:
    print(name, paper[name], v.grad.item())
    assert abs(paper[name] - v.grad.item()) < 1e-4
print("Test passed")

n=x2*w2+x1*w1+b
o=torch.tanh(n)
o.backward()
paper = {'x1':0.393231795 , 'x2': 0.1966158975, 'w1': 0.78646359, 'w2': -1.57292718, 'b': 0.78646359}   # hand values
for name, v in [('x1',x1),('x2',x2),('w1',w1),('w2',w2),('b',b)]:
    print(name, paper[name], v.grad.item())
    assert abs(2*paper[name] - v.grad.item()) < 1e-4
