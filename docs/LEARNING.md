# Learning resources

All links were checked to resolve on 2026-10-21 unless marked otherwise.

## Must read first
- Weber et al. 2019, Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional
  Networks for Financial Forensics. https://arxiv.org/abs/1908.02591
  Read Table 1, the split description and the step-43 discussion. Short.
- Kipf & Welling 2017, Semi-Supervised Classification with Graph Convolutional Networks.
  https://arxiv.org/abs/1609.02907  (the A_hat formula is in section 2)
- Elliptic dataset page (Kaggle, licence and file description).
  https://www.kaggle.com/datasets/ellipticco/elliptic-data-set

## Graph neural networks
- Hamilton, Ying, Leskovec 2017, GraphSAGE. https://arxiv.org/abs/1706.02216
- Velickovic et al. 2018, Graph Attention Networks. https://arxiv.org/abs/1710.10903
- Hamilton, Graph Representation Learning book (free). https://www.cs.mcgill.ca/~wlh/grl_book/
  Chapters 1 and 5 first.
- A Gentle Introduction to Graph Neural Networks (Distill). https://distill.pub/2021/gnn-intro/
- PyG introduction by example. https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html
- PyG Elliptic dataset class.
  https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.EllipticBitcoinDataset.html
- Pareja et al. 2020, EvolveGCN (temporal GNN, stretch). https://arxiv.org/abs/1902.10191

## Imbalance and metrics
- Lin et al. 2017, Focal Loss for Dense Object Detection. https://arxiv.org/abs/1708.02002
- Saito & Rehmsmeyer 2015, The Precision-Recall Plot Is More Informative than the ROC Plot
  When Evaluating Binary Classifiers on Imbalanced Datasets.
  https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432
- scikit-learn model evaluation (average precision, PR curve).
  https://scikit-learn.org/stable/modules/model_evaluation.html

## Explainability
- Lundberg & Lee 2017, A Unified Approach to Interpreting Model Predictions (SHAP).
  https://arxiv.org/abs/1705.07874
- SHAP docs. https://shap.readthedocs.io/en/latest/
- Ying et al. 2019, GNNExplainer. https://arxiv.org/abs/1903.03894

## Follow-on datasets and papers
- Elmougy & Liu 2023, Elliptic++ (KDD '23). https://arxiv.org/abs/2306.06108
  Data: https://github.com/git-disl/EllipticPlusPlus
- Bellei et al. 2024, The Shape of Money Laundering: Subgraph Representation Learning on the
  Blockchain (Elliptic2). https://arxiv.org/abs/2404.19109

## Context
- BCG Global Fintech Report 2026 (June 2026), the AML and human-in-the-loop passages.
  https://web-assets.bcg.com/b1/d5/797002c6444898f327e5cb012b11/fintech-report-may-2026.pdf
- UK FCA financial crime pages (background on SARs and firms' duties).
  https://www.fca.org.uk/firms/financial-crime
  The FATF recommendations page returned 403 to a script; open it in a browser:
  https://www.fatf-gafi.org/en/publications/Fatfrecommendations/Fatf-recommendations.html

## Concepts to be able to explain
- [ ] Why a temporal split, and why time steps are clean units in Elliptic
- [ ] What the 166 features are; local vs aggregated; why aggregated features blur RF vs GNN
- [ ] Precision, recall, F1, FPR, PR-AUC; the PR baseline equals prevalence
- [ ] Recall at fixed FPR, oracle vs honest, and how the threshold is picked on validation
- [ ] Alert volume per step and an alert budget
- [ ] Derive A_hat = D^-1/2 (A+I) D^-1/2 and compute it for a 4-node path graph
- [ ] Why sparse matrices; the memory cost of dense A at 204k nodes
- [ ] GraphSAGE mean aggregation vs GCN; GAT attention
- [ ] Transductive vs inductive; why no leakage here
- [ ] BCE, weighted BCE, focal loss; why compute in logit space
- [ ] Why reweighting changes calibration
- [ ] What SHAP additivity means and its limits with correlated features
- [ ] What GNNExplainer optimises and why it varies by seed
- [ ] Concept drift and the step-43 shutdown
- [ ] Why the output is a ranking for humans, and what a SAR is
