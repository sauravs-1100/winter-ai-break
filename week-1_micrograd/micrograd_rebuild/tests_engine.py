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


def numerical_grad(f,vl,i,h=1e-6):
    o1=f(vl)
    g=vl[i].grad
    o1.to_0()
    vl[i]=vl[i]+h
    o2=f(vl)
    o2.to_0()
    assert abs(((o2.data-o1.data)/h)-g)<1e-3

def f_mul(xs):              
    a, b = xs[0], xs[1]
    out=a*b
    out.backward()
    return out  
def f_add(xs):              
    a, b = xs[0], xs[1]
    out=a+b
    out.backward()
    return out
def f_tanh(xs):
    out=xs[0].tanh()
    out.backward()
    return out
def f_exp(xs):
    out=xs[0].exp()
    out.backward()
    return out
def f_div(xs):
    a, b = xs[0], xs[1]
    out=a/b
    out.backward()
    return out    
def f_pow(xs):
    out=xs[0]**2
    out.backward()
    return out  
xs=[Value(2),Value(3)]       
numerical_grad(f_mul,xs.copy(),0)
numerical_grad(f_mul,xs.copy(),1)
numerical_grad(f_div,xs.copy(),0)
numerical_grad(f_div,xs.copy(),1)
numerical_grad(f_add,xs.copy(),0)
numerical_grad(f_add,xs.copy(),1)
numerical_grad(f_tanh,[xs[0]].copy(),0)
numerical_grad(f_exp,[xs[0]].copy(),0)
numerical_grad(f_pow,[xs[0]].copy(),0)




a=Value(1)
print(2-a)
print(2/a)
print(0/a)
assert (0/a).data==0
assert (8/a).data==8