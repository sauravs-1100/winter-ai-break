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

import numpy as np
import matplotlib.pyplot as plt

model = MLPClassifier(hidden_layer_sizes=(16, 16), activation="tanh",
                      solver="lbfgs", max_iter=2000, random_state=0)
model.fit(x, y)
acc = model.score(x, y)

# 3. Grid covering the data, with a margin
x_min, x_max = x[:, 0].min() - 0.5, x[:, 0].max() + 0.5
y_min, y_max = x[:, 1].min() - 0.5, x[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 25),
                     np.linspace(y_min, y_max, 25))
grid = np.c_[xx.ravel(), yy.ravel()]          # 625 points

# 4. Ask the model about every grid point
preds = model.predict(grid)                   # -1 or +1 for each point
print("grid points:", len(grid), "| predictions:", len(preds))

# 5. Reshape back into a grid and plot
Z = preds.reshape(xx.shape)
plt.contourf(xx, yy, Z > 0, alpha=0.3, cmap="coolwarm")
plt.scatter(x[:, 0], x[:, 1], c=y, cmap="coolwarm", edgecolors="k")
plt.title(f"Decision boundary (accuracy {acc:.0%})")
plt.savefig("moons_boundary_demo.png", dpi=150)
plt.show()