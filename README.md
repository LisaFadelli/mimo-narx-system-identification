# MIMO NARX System Identification

*Team project for INFO-F-422 Statistical Foundation of Machine Learning, Université libre de Bruxelles (2025-2026)*
| | |
|---|---|
| **Problem** | Learn a system with two inputs and two outputs whose equations are unknown |
| **Data** | 1000 training time steps and two test input sequences of 1000 steps each |
| **Challenge** | The test outputs are not provided, so each prediction is fed back into the model and errors can accumulate |
| **Methods** | Linear, Ridge and Lasso regression, polynomial features, Random Forest, MLP and LSTM (LSTM on simulated system only) |
| **Key findings** | On both simulated systems, Polynomial Ridge scored lower error than the Random Forest, MLP and LSTM models |

## Approach
 
```mermaid
flowchart LR
    A[Simulate two<br>known systems] --> B[Select lags<br>d, na, nb]
    B --> C[Compare<br>models]
    C --> D[Test recursive<br>predictions]
    D --> E[Apply to the<br>unknown system]
    E --> F[Five-MLP<br>ensemble]
```

1. We simulated two systems with known equations, with known equations, with configurable series length and noise
2. We searched 64 combinations of delay (d), output lag (na) and input lag (nb). The scikit-learn searches used time-ordered cross-validation (expect MLP searches that used a chronological hold-out split)
3. Compared model families
4. Tested long horizon behavior. Starting from zero initial conditions, each model resused its own predictions to generate the sequence. We explored output clipping and ensembling to improve stability. CLipping was not applied to the LSTM or the final MLP.
5. We compared Polynomial Ridge, Random Forest and MLP models.

### Results on the simulated systems
Test error over a 1000-step recursive prediction, measured as NMSE. Lower is better. 
For the first system (NARX1) the lowest NMSE score was for the Linear Regression (0.254), for the second system (NARX2) it was the Polynomial Ridge. 

### Final model for the unknown system

| | |
|---|---|
|**Setting**|**Choice**|
| Lags (d, na, nb) | (0,0,0): current outputs and inputs predict the next outputs |
| Architecture | MLP with two hidden layers of 32 units and Tanh activation |
| Training | Adam optimiser, MSE loss, 200 epochs |


### Limitations
- The main NARX1 results use a data seed for which training and test sequences settle in the same regime. They do not show robustness across regimes.
- LSTm received less hyperparameter tuning than other approaches and was not applied to the unknown system
