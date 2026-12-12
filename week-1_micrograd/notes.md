Derivatives
*out.grad is very important as it is the heart of chain rule
#add
1*out.grad
#mul as d(ab)/db=a
self.grad=other.data*out.grad
other.grad=self.data*out,grad

#tanh
n=tanh
1-n^2 *out.grad

#exp
n=exp
exp*out.grad

#pow self**other
other*self**(other-1) *out.grad