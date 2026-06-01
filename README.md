# Nonparametric Regression with KNN for Correlated Data

This project demonstrates nonparametric regression methods including k-Nearest Neighbors (KNN) and kernel smoothing for time series data.

## Business context

In practice, data rarely arrive as clean, independent observations. Instead, we deal with sequences --- sensor logs, financial returns, or monthly labor force reports --- where one point affects the next. This chapter tackles nonparametric regression in such correlated settings. We'll focus on stationary sequences and uniform mixing, and show how familiar techniques like kernel smoothing and k-nearest neighbors (k-NN) extend to handle these challenges. We'll also dig into Python implementations with real-world time series.

Let (Xt,Yt) be a strictly stationary sequence: the joint distribution is invariant under time shifts. We assume dependence weakens over time but does not disappear. Our goal is to estimate:

To control the dependency, we require a uniform mixing condition to ensure distant observations behave almost independently, so large-sample approximations (like the Central Limit Theorem) still apply.

## Article

Medium article: [Nonparametric Regression using K-NN for Correlated Data](https://medium.com/@kylejones_47003/nonparametric-regression-using-k-nn-for-correlated-data-in-python-example-with-labor-1cb71a84479b)

## Project Structure

```
.
├── README.md           # This file
├── main.py            # Main entry point
├── config.yaml        # Configuration file
├── requirements.txt   # Python dependencies
├── src/               # Core functions
│   ├── core.py        # Nonparametric regression functions
│   └── plotting.py    # Tufte-style plotting utilities
├── tests/             # Unit tests
├── data/              # Data files
└── images/            # Generated plots and figures
```

## Configuration

Edit `config.yaml` to customize:
- Data source URL or local file
- Feature engineering (max lag)
- Model parameters (KNN neighbors, kernel bandwidth)
- Train/test split date
- Output settings

## Methods

### k-Nearest Neighbors (KNN)
- Nonparametric regression using lag features
- Predicts based on k nearest neighbors in feature space
- Suitable for nonlinear relationships

### Kernel Smoothing
- Nonparametric smoothing using kernel regression
- Automatically selects bandwidth via cross-validation
- Captures underlying trend in noisy data

## Caveats

- By default, uses daily minimum temperature data from a public repository.
- KNN performance depends on lag feature selection and number of neighbors.
- Kernel smoothing bandwidth selection can be computationally intensive for large datasets.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).