"""PCA 관련 코드"""

import numpy as np

C = np.array([[2,2,0,0,0],
              [2,2,0,0,0],
              [0,0,1,0,0],
              [0,0,0,0.5,0],
              [0,0,0,0,0.2]])





x1 = np.array([1,1,0,0,0]).T
x2 = np.array([2,2,1,0,0]).T
x3 = np.array([-1,-1,3,0,0]).T

eig = np.linalg.eigh(C)

X = np.array([[1,2,3,4],
              [5,5,6,7],
              [1,4,2,3],
              [5,3,2,1],
              [8,1,2,2]])

X_norm = (X-np.mean(X,axis=0))/np.std(X,axis=0,ddof=1)



C = np.cov(X_norm,rowvar = False)

w,v = np.linalg.eigh(C)


p_matrix = v[:,2:]
print(p_matrix)

new = X_norm @ p_matrix
print(new)



C = np.array([[2,2,0,0,0],
              [2,2,0,0,0],
              [0,0,1,0,0],
              [0,0,0,0.5,0],
              [0,0,0,0,0.2]])
w,v = np.linalg.eigh(C)
print(v)

p_matrix = np.column_stack((v[:,-1],v[:,-2]))
print(p_matrix)

x1 = np.array([1,1,0,0,0])
x2 = np.array([2,2,1,0,0])
x3 = np.array([1,-1,3,0,0])

X = np.row_stack((x1,x2,x3))

new = X @ p_matrix
print(new)

print(w)