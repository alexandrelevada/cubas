# CuBAS: Curvature-Based Adaptive Sampling
When only a small fraction of a labeled pool can be used for training, which
examples should be kept? We study this question through a local statistical
model of label agreement: a $q$-state Potts field on the $k$-nearest-neighbor
graph, fitted by pseudo-likelihood. We prove that the ratio between its two
local Fisher quantities, the squared score and the log-likelihood curvature, is
a node-level Rao score statistic; it reduces exactly to the $k$-NN vote margin
for two classes and separates homogeneous from out-voted vertices exponentially
fast in general. The analysis yields CuBAS, a model-free selection rule whose
three ingredients are formally justified: curvature strata, a $\beta$-free
filter for probable label errors, and class-stratified allocation, whose
variance advantage decays as $(1-f)/f$ with the budget fraction $f$. On 60
OpenML datasets and seven classifiers, CuBAS is the best of eight methods at a
10\% budget for every classifier (mean rank 2.94), beating entropy-based
uncertainty sampling by up to 2.6 percentage points (significant for five
classifiers) and stratified sampling for six; its advantage vanishes above
about 40\%, where uncertainty sampling leads. Casting a sequential variant as
greedy maximisation of a submodular coverage function, we explain with
a-posteriori certificates why its fast surrogate underperforms.

## To reproduce the results of the paper

run CuBAS_v2 --group all --reps 20 --classifier knn logreg mlp rf svm nb tree --methods random stratified entropy kcenter cubas_strat_prop cubas_strat_prop_clean cubas_seq cubas_seq_nms
