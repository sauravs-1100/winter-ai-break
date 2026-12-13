from engine import Value
x1=Value(1)
x2=Value(-2)
w1=Value(0.5)
w2=Value(0.25)
b=Value(0.5)
n=x2*w2+x1*w1+b
o=n.tanh()
o.backward()
paper = {'x1':0.393231795 , 'x2': 0.1966158975, 'w1': 0.78646359, 'w2': -1.57292718, 'b': 0.78646359}   # hand values
for name, v in [('x1',x1),('x2',x2),('w1',w1),('w2',w2),('b',b)]:
    print(name, paper[name], v.grad)
    assert abs(paper[name] - v.grad) < 1e-3
print("Test passed")

def numerical_grad(v):
    x1=Value(1)
    x2=Value(-2)
    w1=Value(v)
    w2=Value(0.25)
    b=Value(0.5)
    n=x2*w2+x1*w1+b
    o=n.tanh()
    return o
h=1e-6
print((numerical_grad(0.5+h)-numerical_grad(0.5))/h)