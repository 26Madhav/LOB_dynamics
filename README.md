# Limit Order Book Dynamics: Cross Sectional Study

*Based on: Cont, Degond, and Xuan, "A Mathematical Framework for Modelling Order Book Dynamics" (2023)*

This project implements a mathematical model of price dynamics in a stock exchange, using empirical order book data from five major US stocks. 

The primary objective is to estimate the probability of price changes based on the state of the order book:
> **Given the current state of the order book (the depth sitting at the best ask price vs. the best bid price), what is the probability that the ask price goes up next?**

This probability helps anticipate short term price movements before they materialize, providing valuable information for order placement and execution.

Beyond computing this probability, the project:
* Analyzes spread conditioning (testing whether the probability changes when the spread widens)
* Compares the model predictions against empirical data to verify predictive power
* Measures adverse selection costs for limit orders under different spread regimes
* Integrates Hawkes processes to capture self exciting, clustered order flow
* Provides confidence intervals and hypothesis tests instead of simple point estimates

The analysis is performed on LOBSTER Level 5 data from June 21, 2012, across five stocks: AAPL, AMZN, GOOG, INTC, and MSFT.

## Theoretical Framework: The Kolmogorov Backward Equation

### Order Book Representation
At any given moment, the best ask queue depth is represented by z1 (number of shares available) and the best bid queue depth by z2. When either queue is depleted, the price moves. The relative rates of execution and cancellation determine whether the next price move is up or down.

Cont, Degond, and Xuan (2023) show that if the order flow follows a Poisson process, the joint state (z1, z2) behaves as a continuous time Markov chain. Its generator matrix L can be constructed explicitly, and the Kolmogorov Backward Equation (KBE) yields the analytical probability that the ask price increases before the bid price decreases:

```
P(ask price goes up | z1, z2)
```

This system is solved numerically using a forward Euler scheme with a time step of 0.0005.

### Spread Conditioning
While the original framework assumes constant transition rates, this implementation estimates rates separately under two distinct regimes:
* Regime 1: Spread equal to 1 tick (representing tight spread, high liquidity states)
* Regime 2: Spread greater than or equal to 2 ticks (representing wider spread states)

This conditioning captures changes in market participant behavior, as wider spreads often accompany higher adverse selection risk.

### Hawkes Process Integration
Poisson processes assume independent event arrivals, meaning each order is unrelated to prior events. In reality, order flow exhibits clustering (self exciting behavior): a large market order often triggers further activity, and cancellation waves trigger more cancellations. A Hawkes process captures this clustering by adding a kernel function that temporarily boosts the arrival intensity after each event.

This project implements a Hawkes extension to analyze how much of the discrepancy between the Poisson model and empirical data can be explained by self excitation.

## Dataset Description

The dataset comprises LOBSTER Level 5 order book samples from June 21, 2012. The distribution of events across the five analyzed assets is summarized below:

* **AAPL**: 287,931 total events. Highly skewed toward Regime 2 (99.5%) with only 0.5% in Regime 1. Market orders represent 18.9% of events in Regime 1 and 8.2% in Regime 2.
* **AMZN**: 153,040 total events. Highly skewed toward Regime 2 (99.2%) with only 0.8% in Regime 1. Market orders represent 19.0% of events in Regime 1 and 5.8% in Regime 2.
* **GOOG**: 108,744 total events. Highly skewed toward Regime 2 (99.8%) with only 0.2% in Regime 1. Market orders represent 22.5% of events in Regime 1 and 7.1% in Regime 2.
* **INTC**: 569,608 total events. Highly liquid with 75.4% of events in Regime 1 and 24.6% in Regime 2. Market orders represent 6.2% of events in Regime 1 and 1.6% in Regime 2.
* **MSFT**: 587,003 total events. Highly liquid with 74.8% of events in Regime 1 and 25.2% in Regime 2. Market orders represent 6.2% of events in Regime 1 and 1.8% in Regime 2.

Each LOBSTER file has two components:
* Message file: contains one row per event, recording timestamp, order type, size, price, and direction
* Orderbook file: records the state of the top 5 depth levels at each event, including prices and volumes

Order sizes are normalized to units of 100 shares. Spreads are measured in ticks, where tick size is $0.01 for all five stocks.

> **Note on AAPL, AMZN, and GOOG:** These high priced stocks almost always trade with a spread of 2 or more ticks. Consequently, Regime 1 data is sparse for these tickers (representing only 38 to 182 seconds of the trading day). INTC and MSFT each have roughly 5 hours of Regime 1 data, providing the most reliable comparisons between the two regimes.

## Codebase Organization

The implementation consists of the following core modules:

* **`data_loader.py`**: Loads LOBSTER messages and order book states, automatically detects tick sizes, and classifies events into submissions, cancellations, and market orders. It segments events into spread regimes.
* **`calibration.py`**: Estimates Poisson transition rates. It counts event occurrences for each depth level and divides by the duration spent in that regime to build rate matrices.
* **`kbe_engine.py`**: Constructs the generator matrix L on a 6 by 6 grid representing best bid and ask depths. It solves the Kolmogorov Backward Equation using a forward Euler scheme to compute the analytical probability surface.
* **`validation.py`**: Compares the analytical KBE solution, Monte Carlo simulations of the Poisson process, and empirical frequencies to check model consistency and measure the model to reality gap.
* **`bootstrap.py`**: Performs statistical inference using a block bootstrap (10 minute blocks resampled with replacement) to construct confidence intervals for probability differences. It also runs permutation and binomial tests.
* **`economic_analysis.py`**: Evaluates predictive performance using directional accuracy, log scores, and estimated adverse selection costs.
* **`hawkes_data_loader.py`**: Extracts interarrival times and events to prepare data for self exciting point processes.
* **`hawkes_calibration.py`**: Fits univariate Hawkes processes using maximum likelihood estimation (via the L BFGS B optimization algorithm with multiple starts to avoid local minima). It enforces a lower bound on baseline rates to ensure simulation stability.
* **`hawkes_validation.py`**: Simulates the calibrated Hawkes process with a warm start (using stationary excitation levels and a burn in period) to assess how self excitation reduces the model to reality discrepancy.
* **`plotting.py`**: Generates publication quality figures using a colorblind safe palette and serif typography.
* **`run_pipeline.py`**: Coordinates the entire workflow.

## Repository Structure

* **`data/`**: Directory containing LOBSTER sample files for each stock.
* **`src/`**: Source code folder containing the modules described above.
* **`results/`**: Output data tables, LaTeX code, and per ticker calculations.
* **`figures/`**: Generated charts and publication graphics.

## Installation and Usage

### Dependencies
This project requires the following Python libraries: `numpy`, `pandas`, `scipy`, `matplotlib`, and `joblib`.

### Running the Pipeline
To execute the pipeline:
```bash
python src/run_pipeline.py
```
The script accepts optional command arguments such as fast (to skip Hawkes simulations and reduce bootstrap runs) and tickers (to select specific assets).

### Generated Outputs
Running the pipeline generates:
* Output CSV datasets in the results directory
* Publication graphics (both PDF and PNG formats) in the figures directory
* A LaTeX formatted summary table in the results directory

## Empirical Results

### Spread Distributions
![Spread distribution by ticker](figures/publication/fig1_spread_distribution.png)

INTC and MSFT represent highly liquid assets, spending the vast majority of the trading day with a spread of 1 tick. Conversely, AAPL, AMZN, and GOOG are high priced assets that rarely trade at a 1 tick spread, which shapes the subsequent empirical findings.

### Probability Surfaces
![KBE probability surfaces](figures/publication/fig2_kbe_surfaces.png)

Each row corresponds to one ticker, with columns presenting:
* Left: Regime 1 surface (tight spread probability for each state)
* Middle: Regime 2 surface (wide spread probability for the same states)
* Right: The difference (Regime 2 probability minus Regime 1 probability), showing the directional impact of spread widening

The impact of spread widening varies across assets. INTC displays a negative difference, where a wider spread corresponds to a lower probability of an upward price move, aligning with classic adverse selection theory. MSFT, on the other hand, shows a positive difference. This cross sectional heterogeneity represents a genuine empirical characteristic rather than a model artifact.

### Statistical Significance of the Spread Effect
![ΔP with bootstrap confidence intervals](figures/publication/fig3_deltaP_bootstrap.png)

Each panel represents a single ticker, with states ordered by the magnitude of the difference. Colors indicate statistical significance: red indicates significantly positive differences, blue indicates significantly negative differences, and grey indicates differences that are not statistically significant at the 95% confidence level.

* INTC: 19 of the 36 states exhibit significantly negative differences, meaning the model predicts a lower probability of an upward price movement in wider spread conditions.
* MSFT: 23 of the 36 states show significant differences, which are predominantly positive.
* AAPL, AMZN, and GOOG: No cells show significant differences, primarily due to the sparsity of Regime 1 data.

### Directional Prediction Performance
![Directional accuracy](figures/publication/fig4_directional_accuracy.png)

For each event, the model predicts the direction of the next ask price change (upward if the KBE probability exceeds 0.5, downward otherwise). The directional hit rate performance compared against a 50% baseline is summarized below:

* **AAPL**: 51.2% accuracy in Regime 1 (not significant); 49.3% accuracy in Regime 2 (not significant).
* **AMZN**: 63.2% accuracy in Regime 1 (significant, p value &lt; 0.001); 56.5% accuracy in Regime 2 (significant, p value &lt; 0.001).
* **GOOG**: 29.2% accuracy in Regime 1 (not significant due to sparse data); 47.3% accuracy in Regime 2 (not significant).
* **INTC**: 76.3% accuracy in Regime 1 (significant, p value &lt; 0.001); 21.9% accuracy in Regime 2 (not significant).
* **MSFT**: 64.7% accuracy in Regime 1 (significant, p value &lt; 0.001); 18.6% accuracy in Regime 2 (not significant).

INTC, MSFT, and AMZN all demonstrate strong and statistically significant predictive accuracy in Regime 1. For INTC, the model correctly predicts the direction of the next price move in 76.3% of cases, well above the random baseline. The Regime 2 results for INTC and MSFT highlight a systematic limitation of the Poisson assumption, where the model overestimates upward probability in wider spread states.

### Log Scores and Calibration
![Log score improvement](figures/publication/fig5_log_score.png)

The log score evaluates the calibration of the model probabilities. A positive value indicates that the model outperforms random guessing, whereas a negative value indicates poorer performance. Only INTC and MSFT in Regime 1 show positive improvement. Other combinations exhibit negative values, indicating that the Poisson model probabilities tend to be overconfident in the incorrect direction, matching the directional accuracy findings.

### Order Flow Intensity Profiles
![Rate matrix comparison](figures/publication/fig6_rate_matrices.png)

Calibrated arrival rates for each event type are plotted by price level relative to the best quote, comparing Regime 1 and Regime 2.
* Market order rates are approximately three times higher in Regime 1 than in Regime 2 across all assets.
* Submission rates decrease as distance from the best quote increases.
* Cancellation rates peak near the best quote level where activity is concentrated.

### Three Way Model Validation
![Three way validation](figures/publication/fig8_three_way_validation.png)

A scatter plot compares the empirical frequency of upward price moves against model predictions. Points close to the diagonal line represent high accuracy. The Mean Absolute Error (MAE) and Correlation metrics across different regimes are:

* **INTC**:
  * Regime 1: KBE to MC MAE is 0.063, KBE to Empirical MAE is 0.245, MC to Empirical MAE is 0.221, correlation is 0.529.
  * Regime 2: KBE to MC MAE is 0.113, KBE to Empirical MAE is 0.297, MC to Empirical MAE is 0.239, correlation is negative 0.249.
* **MSFT (Regime 1)**: KBE to MC MAE is 0.066, KBE to Empirical MAE is 0.305, MC to Empirical MAE is 0.267, correlation is 0.217.
* **AMZN (Regime 2)**: KBE to MC MAE is 0.070, KBE to Empirical MAE is 0.180, MC to Empirical MAE is 0.231, correlation is 0.440.

The KBE engine and Monte Carlo simulations agree closely (with a mean absolute error between 0.06 and 0.11), verifying mathematical consistency. The discrepancy between the model and empirical data (mean absolute error between 0.18 and 0.41) represents the model to reality gap that self exciting Hawkes processes aim to address.

### Adverse Selection Cost Comparisons

Expected adverse selection costs comparison under Regime 1 and Regime 2 demonstrates the impact of spread widening:

* **AAPL**: Expected adverse selection decreases by 0.4% (from 0.533 ticks in Regime 1 to 0.529 ticks in Regime 2).
* **AMZN**: Expected adverse selection increases by 0.4% (from 0.533 ticks in Regime 1 to 0.535 ticks in Regime 2).
* **GOOG**: Expected adverse selection increases by 13.3% (from 0.475 ticks in Regime 1 to 0.538 ticks in Regime 2).
* **INTC**: Expected adverse selection increases by 22.4% (from 0.505 ticks in Regime 1 to 0.618 ticks in Regime 2).
* **MSFT**: Expected adverse selection increases by 60.3% (from 0.499 ticks in Regime 1 to 0.800 ticks in Regime 2).

For INTC and MSFT, expected adverse selection costs rise by 22% to 60% when the spread is wide. A limit sell order placed at the ask faces an extra 0.11 to 0.30 ticks of expected cost in Regime 2 compared to Regime 1. For the other three assets, the effect is negligible, which is consistent with the lack of Regime 1 data.

### Summary of Key Results
* The Kolmogorov Backward Equation model achieves high directional predictive accuracy for liquid assets in tight spread environments. For example, INTC reaches 76.3% accuracy and MSFT reaches 64.7% accuracy.
* Expected adverse selection costs increase by 22% to 60% in wide spread environments for highly liquid assets.
* The directional impact of spread widening is asset dependent: INTC shows a lower upward price probability as spreads widen, whereas MSFT shows a higher probability.
* Block bootstrap confidence intervals verify that the spread impact is statistically significant for the majority of state combinations in liquid stocks.
* The Poisson framework demonstrates mathematical consistency, but leaves a gap when compared to empirical data.
* Self exciting Hawkes models offer a mathematical explanation for this gap by accounting for clustered order flow arrivals.

### Statistical Significance Summary

* **Directional Accuracy**: Regime 1 accuracy is significantly above 50% for INTC, MSFT, and AMZN (binomial test p value &lt; 0.001).
* **Cell Level Significance**: Bootstrap confidence intervals show significant differences for 21 out of 36 cells for INTC, 23 out of 36 cells for MSFT, and 0 out of 36 cells for AMZN.
* **Negative Difference Fraction**: Permutation tests show that the negative difference fraction is not significantly different from random (p value of 0.964 for INTC, 0.825 for MSFT, and 0.995 for AMZN).

*Data Source: LOBSTER Level 5 order book samples from June 21, 2012.*  
*Reference: Cont, Degond, and Xuan (2023), "A mathematical framework for modelling order book dynamics".*