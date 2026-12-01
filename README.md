# State-Dependent Tactical Drift & Absorbing Markov Chain Expected Threat (ΔxT): Lionel Messi (WC 2022 vs. WC 2026)

A quantitative investigation into **game-state-conditioned positional drift**—examining how Lionel Messi maintained central second-striker/half-space invariance during high-pressure/trailing states in FIFA World Cup 2022 (e.g., vs. Saudi Arabia), whereas in FIFA World Cup 2026 (e.g., vs. Egypt, Cape Verde, and England) trailing or congested match states triggered a lateral drift toward the **out-wide right touchline ($y > 65$)**, altering his **Markov Chain Expected Threat ($\Delta xT$)** profile.

## Mathematical Formulation
1. **Absorbing Markov Chain Expected Threat ($xT$):** Using empirical StatsBomb Open Data from FIFA World Cup 2022, the pitch ($120 \times 80$) is discretized into a $12 \times 8$ Markov state grid $Z$:
   $$xT(z) = P(\text{shot} \mid z) P(\text{goal} \mid \text{shot}, z) + P(\text{move} \mid z) \sum_{z' \in Z} T(z \to z') \, xT(z')$$
2. **Game-State Conditioned Transition ($S \in \{\text{Leading/Level}, \text{Trailing}\}$):** Evaluates the conditional probability of lateral touchline drift $P(y > 65 \mid S = \text{Trailing})$ and its impact on per-action threat progression:
   $$\Delta xT = xT(z_{\text{end}}) - xT(z_{\text{start}})$$

## How to Run
```bash
pip install -r requirements.txt
python state_dependent_xt_analysis.py
```
![Messi State-Dependent Markov xT Analysis](messi_state_dependent_xt.png)
