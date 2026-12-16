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
Value(Data=4.9574471689288115)
Value(Data=0.07186321593340246)
Value(Data=0.034982101982685906)
Value(Data=0.022806786398219828)
Value(Data=0.016807371137309738)
Value(Data=0.013255046709052337)
Value(Data=0.010913895064599614)
66

3. 1- It doesn't reaches the value(never). This is because of overshooting. It moves from a better value to a worser one. It jumps past the minimum, so it will lose the property of reducing its value.


## Pytorch
Even in pytorch the gradients get accumulated on running backward twice which can be verified by 02_autograd.py program. And the second backward is blocked because of the objects will be freed by pytorch after accessing it by backward. it does that to save memory as there will be billion of intermediate data which takes a lot of memory when occupied. So, pytorch intentionally frees that storage.

## Timing: my engine vs PyTorch (same 3→4→4→1 network)
| | ms per step |
| --- | --- |
| My engine | 0.715|
| PyTorch | 0.155 |

Why PyTorch is faster: Because for every operation a new python object is created for every task but whereas in pytorch it is handled by matrices.