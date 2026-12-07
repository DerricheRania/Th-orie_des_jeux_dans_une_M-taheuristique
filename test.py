import numpy as np


rng = np.random.default_rng(42)
print(rng.random(3))      # toujours les mêmes 3 nombres
rng = np.random.default_rng(42)
print(rng.random(3))      # les mêmes encore
rng = np.random.default_rng(7)
print(rng.random(3))      # d'autres nombres