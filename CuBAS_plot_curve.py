import warnings
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

entropy = np.loadtxt('entropy.txt')
cubas = np.loadtxt('cubas.txt')

F = list(range(len(cubas)))

# ---------------------------------------------------------------------------
# Plot accuracy curves
# ---------------------------------------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(entropy, c='r',  marker='^', label='Entropy Sampling')
plt.plot(cubas,  c='b',  marker='o', label='CuBAS')
plt.xlabel('Datasets')
plt.ylabel('Average balanced accuracy')
plt.legend()
plt.tight_layout()
plt.show()
plt.close()