# Acknowledgments & Attribution

This repository is an independent, educational proof-of-concept and principle verification project.

1. **SADL & SIGReg Regularization**
   - The Supply And Demand Loss (`SADLRegularizer`, `relative_excitation_capacity`, `canonical_capacity_fraction`) and `SIGReg` implementations in `src/mm_jepa/regularizers.py` are clean-room PyTorch re-implementations based on the paper and official open-source repository by **Junhan Sun et al.** (State Key Laboratory of CAD&CG, Zhejiang University):
     - Paper: *SADL: On the Demand-Supply Geometry of Representation Collapse* ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596))
     - Official Repository: [https://github.com/zju3dv/SADL](https://github.com/zju3dv/SADL)
   - Minor numerical adaptation: symmetric positive-definite log-determinants use Cholesky factorization (`2 * sum(log(diag(L)))`) for native Apple Silicon MPS compatibility while maintaining mathematical equivalence to `slogdet`.

2. **JEPA Architecture**
   - Inspired by Yann LeCun's Joint-Embedding Predictive Architecture (*A Path Towards Autonomous Machine Intelligence*, 2022) and the LeWM / INTACT world-model line of work.

3. **Scope Disclaimer**
   - This project is **not** an official implementation of any unreleased work (including the teased *"True Intelligence"* paper). It is a small-scale synthetic benchmark verification built to study SADL's anti-collapse geometry and cross-modal latent prediction behavior.
