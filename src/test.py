import numpy as np

hnodes = 5
inodes = 2
onodes = 1

wih=np.random.normal(0.0, pow(hnodes,-0.5),(hnodes, inodes))
print(wih)
print(wih.shape)