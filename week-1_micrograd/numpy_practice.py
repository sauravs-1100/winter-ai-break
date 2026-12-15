import numpy as np
# from numpy import reshape
n=np.linspace(1.2,3.2,5,dtype=np.int64)
print(np.shape(n))
b=n[:,np.newaxis]
print(b)
print(np.shape(b))
print(b[n<3])
n=n+1
print(n)
a= n<3
print(type(a))

a = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [4, 10, 11, 12]])
b=np.nonzero(a<5)
print(b)

a1 = np.array([[1, 1],
               [2, 2]])

a2 = np.array([[3, 3],
               [4, 4]])
print(np.min(a2,axis=0))
print(a2[1,:])
print(np.vstack((a1,a2)))
print(np.hstack((a1,a2)))

data = np.array([[1, 2], [3, 4], [5, 6]])
ones_row = np.array([[1], [1],[1]])
print(data + ones_row)
print(np.random.random(3))
a = np.array([11, 11, 12, 13, 14, 15, 16, 17, 12, 13, 11, 14, 18, 19, 20])
unique_values, indices_list = np.unique(a, return_index=True)
print(indices_list)

a_2d = np.array([[1, 2, 4, 4], [5, 6, 7, 8], [9, 10, 11, 8], [1, 2, 3, 10]])

print(np.unique(a_2d,axis=0))
print(np.unique(a_2d,axis= 1))
a = np.array([2, 1, 5, 7, 4, 6, 8, 14, 10, 9, 18, 20, 22])
import matplotlib.pyplot as plt
plt.plot(a)
plt.show()
x = np.linspace(0, 5, 20)
y = np.linspace(0, 10, 20)
plt.plot(x, y, 'purple') # line
# plt.plot(x, y, 'o')      # dots
plt.show()