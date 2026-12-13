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


## Day 4: looked up
1. self.backward used instead of out.backward
In a hurry I mistyped self instead of out and initilaly I am unable to spot it as the error.

2. Forgot __rsub__ and __rdiv__
I thought it will be handled by __radd__ but then I realised that first to go to radd it should pass through rsub.

3. zero div in rdiv is not handled.

4. I used self inside the backward function.

5. Forgot setting zero gradient before every checking.

6. In pow I added to the power also a child but it is a float/int quantity. Then I corrected it.

## Learning-rate experiment

1. 0.001 - More time taken to reach 0.01.For e.g., it took like 3.8k run.

2. 0.05 - It takes less time to reach 0.01

3. 1- It doesn't reaches the value(never). As this is a big change, the data produced is small and in the range (-1,1). So, updating by 1 will change the value significantly and changes the sign.