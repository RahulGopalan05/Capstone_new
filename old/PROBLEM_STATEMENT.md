# Systematic Transferability Analysis of Adversarial Attacks Against Network Intrusion Detection Systems

## 1. The Research Problem

Machine learning-based Network Intrusion Detection Systems (ML-NIDS) are increasingly deployed in production networks to detect cyberattacks. However, these systems are vulnerable to adversarial machine learning attacks, where attackers craft malicious network traffic that evades detection. This research systematically studies the **transferability** of adversarial attacks across diverse ML-NIDS architectures and evaluates **multi-layer adaptive attacks** against defense-in-depth deployments.

## 2. Why It Matters

- **Critical infrastructure at risk:** ML-NIDS protect enterprise networks, cloud infrastructure, and critical systems. Evasion means undetected intrusions.
- **Real-world threat model:** Attackers rarely have white-box access to the exact deployed model. Understanding transferability reveals whether attacks crafted against a surrogate model can fool unknown production systems.
- **Defense-in-depth is standard practice:** Organizations deploy multiple detection layers (anomaly detectors + classifiers). If adaptive attacks can simultaneously evade both layers, current defense strategies need rethinking.
- **Deployment decisions lack evidence:** Security teams choosing which ML architecture to deploy have no systematic guidance on adversarial robustness trade-offs across model families.

## 3. Research Gap

Existing work suffers from three key limitations:

1. **Narrow transferability studies:** Prior work tests 2-3 models. No systematic study covers the full spectrum from linear models to deep networks to anomaly detectors, quantifying transfer rates within and across architectural families.
2. **Unrealistic attack constraints:** Many adversarial ML papers ignore network traffic validity constraints (feature bounds, integer constraints, non-negative values), producing adversarial samples that could never exist on a real network.
3. **Single-layer threat model:** Existing attacks target individual classifiers. No work addresses adaptive attacks that simultaneously optimize against multi-layer defense pipelines (anomaly detector + classifier).

## 4. Novel Contributions

1. **Comprehensive Transferability Matrix:** First systematic N×N transferability analysis across 6 diverse ML architectures (linear, tree-based, neural, anomaly-based), revealing architectural vulnerability patterns with statistical rigor.
2. **Domain-Constrained Adversarial Attacks:** Implementation of 5 attack methods (FGSM, PGD, Genetic Algorithm, RL-based, and a novel adaptive attack) that respect network traffic validity constraints, ensuring all adversarial samples are realizable.
3. **Multi-Layer Adaptive Attack:** Novel attack that simultaneously evades anomaly detection (autoencoder) and classification layers using a combined optimization objective, demonstrating that defense-in-depth provides limited additional security against sophisticated adversaries.

## 5. Research Questions

- **RQ1:** How effectively do adversarial attacks transfer across different ML-NIDS architectural families (linear, ensemble, neural, anomaly-based)?
- **RQ2:** Are within-family transfer rates significantly higher than cross-family transfer rates? Which architectural family is most robust to transferred attacks?
- **RQ3:** Can a multi-layer adaptive attack simultaneously evade anomaly detection and classification layers, and by how much does it outperform single-target attacks against defense-in-depth deployments?
- **RQ4:** What is the minimum perturbation budget (epsilon) required to achieve reliable evasion across different attack methods and model architectures?
- **RQ5:** Which combination of ML architecture and defense strategy provides the strongest robustness against both direct and transferred adversarial attacks?
