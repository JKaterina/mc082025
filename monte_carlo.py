import numpy as np
import pandas as pd
import plotly.graph_objects as go


def calculate_apy(tvl, base_r, u=0.8, r=0.1):
    """
    Compute APY given TVL and base rate.
    u = utilization ratio target (borrow/supply)
    r = reserve factor (protocol keeps some of the interest)
    """
    borrow = u * tvl
    new_u = borrow / tvl
    apy = new_u * base_r * (1 - r)
    return apy


def monte_carlo_apy_simulation(df, principal=1000, num_simulations=500, num_days=365, u=0.8, r=0.1):
    """
    Monte Carlo simulation for portfolio returns using APY modeled via TVL + base rate.
    
    df: DataFrame with columns ['Date', 'TVL (m USD)', 'BASE APY']
    principal: starting portfolio value
    num_simulations: number of Monte Carlo paths
    num_days: forecast horizon
    """
    tvl_series = df['TVL (m USD)'].values
    base_r_series = df['BASE APY'].values 
    
    # Historical APYs (derived)
    historical_apys = [calculate_apy(tvl, base_r, u, r) for tvl, base_r in zip(tvl_series, base_r_series)]
    historical_apys = np.array(historical_apys)
    
    # Convert to daily yield
    daily_yield = (1 + historical_apys) ** (1/365) - 1
    
    mu = daily_yield.mean()
    sigma = daily_yield.std()
    
    simulations = np.zeros((num_days, num_simulations))
    
    for sim in range(num_simulations):
        balance = principal
        path = [balance]
        for _ in range(1, num_days):
            shock = np.random.normal(mu, sigma)
            balance *= (1 + shock)
            path.append(balance)
        simulations[:, sim] = path
    
    return simulations, historical_apys


def performance_metrics(returns, risk_free_rate=0.0, threshold=0.0, alpha=0.05):
    """
    Calculate risk/return metrics from a series of returns.
    
    returns: array-like (daily returns, not prices)
    risk_free_rate: daily risk-free rate (default = 0)
    threshold: minimum acceptable return for Omega (default=0)
    alpha: tail probability for VaR/CVaR (default=0.05 → 95% confidence)
    """
    returns = np.array(returns)
    excess_returns = returns - risk_free_rate
    
    # Sharpe Ratio
    sharpe = np.mean(excess_returns) / np.std(excess_returns, ddof=1)
    
    # Sortino Ratio
    downside_returns = excess_returns[excess_returns < 0]
    downside_std = np.std(downside_returns, ddof=1) if len(downside_returns) > 0 else np.nan
    sortino = np.mean(excess_returns) / downside_std if downside_std > 0 else np.nan
    
    # Omega Ratio
    gains = np.mean(np.maximum(returns - threshold, 0))
    losses = np.mean(np.maximum(threshold - returns, 0))
    omega = gains / losses if losses > 0 else np.nan
    
    # VaR (historical)
    var = np.percentile(returns, 100 * alpha)
    
    # Conditional VaR (Expected Shortfall)
    cvar = returns[returns <= var].mean()
    
    return {
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Omega Ratio": omega,
        "VaR": var,
        "CVaR": cvar
    }


def max_drawdown(values):
    """
    Compute max drawdown from a series of portfolio values.
    """
    values = np.array(values)
    cumulative_max = np.maximum.accumulate(values)
    drawdown = (values - cumulative_max) / cumulative_max
    return drawdown.min()


# df = pd.read_csv("/Users/katerina/Documents/risk_analytics/superform_test_data.csv")  
# sims, hist_apys = monte_carlo_apy_simulation(df, principal=1000, num_simulations=300, num_days=365)
# portfolio_path = sims[:, 0]  # pick one simulation path
# returns = pd.Series(portfolio_path).pct_change().dropna()

# metrics = performance_metrics(returns, risk_free_rate=0.0, threshold=0.0, alpha=0.05)
# mdd = max_drawdown(portfolio_path)





# ---------- APY model (your definition) ----------
def calculate_apy(tvl, base_r, u=0.8, r=0.1):
    """
    APY from TVL & base rate:
      borrow = u * tvl
      utilization = borrow / tvl
      apy = utilization * base_r * (1 - r)
    tvl: TVL in *same units* (level cancels out)
    base_r: base rate (decimal, e.g., 0.05 for 5%)
    u: utilization target (borrow/supply)
    r: reserve factor
    """
    borrow = u * tvl
    new_u = borrow / tvl
    return new_u * base_r * (1 - r)

# ---------- Risk metrics ----------
def performance_metrics(returns, risk_free_daily=0.0, threshold_daily=0.0, alpha=0.05):
    """
    returns: array-like of *daily* returns
    risk_free_daily: daily risk-free rate (decimal)
    threshold_daily: daily hurdle for Omega (e.g., risk-free)
    alpha: tail prob for VaR/CVaR (0.05 -> 95% VaR)
    """
    r = np.asarray(returns)
    er = r - risk_free_daily

    # Handle edge cases safely
    std = np.std(er, ddof=1)
    sharpe = np.nan if std == 0 else np.mean(er) / std

    downside = er[er < 0]
    downside_std = np.std(downside, ddof=1) if downside.size else 0.0
    sortino = np.inf if downside_std == 0 and np.mean(er) > 0 else (np.nan if downside_std == 0 else np.mean(er) / downside_std)

    gains = np.mean(np.maximum(r - threshold_daily, 0.0))
    losses = np.mean(np.maximum(threshold_daily - r, 0.0))
    omega = np.inf if losses == 0 and gains > 0 else (np.nan if losses == 0 else gains / losses)

    var = np.percentile(r, 100 * alpha)          # historical VaR on daily returns
    cvar = r[r <= var].mean() if np.any(r <= var) else var  # fallback if tail empty

    return sharpe, sortino, omega, var, cvar

def max_drawdown(values):
    v = np.asarray(values)
    peak = np.maximum.accumulate(v)
    dd = (v - peak) / peak
    return dd.min()  # negative number

# ---------- Monte Carlo using APY via TVL & Base APY ----------
def monte_carlo_apy_simulation_and_risk(
    df,
    principal=1000.0,
    num_simulations=1000,
    num_days=365,
    u=0.8,
    r=0.1,
    method="bootstrap",            # 'bootstrap' or 'normal'
    risk_free_annual=0.0,          # annualized, decimal (e.g., 0.05)
    omega_hurdle="risk_free",      # 'risk_free' or 'zero'
    alpha=0.05,
    random_state=None
):
    """
    df must contain: ['Date','TVL (m USD)','BASE APY'] where BASE APY is in %
    Returns:
      results: DataFrame with metrics per simulation
      paths:   ndarray [num_days, num_simulations] of portfolio values
      daily_yield_hist: numpy array of historical daily yields used to model shocks
    """
    rng = np.random.default_rng(random_state)

    # Build historical APY (decimal) from TVL & base rate
    base_r = (df['BASE APY'].astype(float).values) / 100.0
    tvl = df['TVL (m USD)'].astype(float).values
    apy_hist = np.array([calculate_apy(tv, br, u=u, r=r) for tv, br in zip(tvl, base_r)])

    # Convert to historical *daily* yield
    daily_yield_hist = (1 + apy_hist) ** (1/365) - 1

    mu, sigma = float(np.mean(daily_yield_hist)), float(np.std(daily_yield_hist, ddof=1))

    # Risk-free & Omega hurdle (daily)
    rf_daily = (1 + risk_free_annual) ** (1/365) - 1
    threshold_daily = rf_daily if omega_hurdle == "risk_free" else 0.0

    # Prepare containers
    paths = np.zeros((num_days, num_simulations), dtype=float)
    sharpe_list, sortino_list, omega_list, var_list, cvar_list, mdd_list = ([] for _ in range(6))

    # Simulate
    for j in range(num_simulations):
        values = np.empty(num_days, dtype=float)
        values[0] = principal

        if method == "bootstrap":
            shocks = rng.choice(daily_yield_hist, size=num_days-1, replace=True)
        else:  # normal
            shocks = rng.normal(mu, sigma, size=num_days-1)

        for t in range(1, num_days):
            values[t] = values[t-1] * (1 + shocks[t-1])

        paths[:, j] = values

        # Daily returns from the path
        rets = values[1:] / values[:-1] - 1.0

        # Metrics
        sh, so, om, va, cv = performance_metrics(
            rets,
            risk_free_daily=rf_daily,
            threshold_daily=threshold_daily,
            alpha=alpha
        )
        mdd = max_drawdown(values)

        sharpe_list.append(sh)
        sortino_list.append(so)
        omega_list.append(om)
        var_list.append(va)
        cvar_list.append(cv)
        mdd_list.append(mdd)

    results = pd.DataFrame({
        "Sharpe": sharpe_list,
        "Sortino": sortino_list,
        "Omega": omega_list,
        "VaR": var_list,
        "CVaR": cvar_list,
        "MaxDrawdown": mdd_list
    })

    return results, paths, daily_yield_hist

# ---------- Helpful summaries & optional visuals ----------
def summarize_metrics(metrics_df):
    """
    Return a compact summary (mean/median/5th/95th percentiles) for each metric.
    """
    q = metrics_df.quantile([0.05, 0.5, 0.95]).rename(index={0.05:"p5",0.5:"median",0.95:"p95"})
    summary = pd.concat([
        metrics_df.mean().to_frame("mean").T,
        q.T
    ], axis=0)
    return summary

def plot_histogram(series, title, x_title):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=series, nbinsx=50, name=title, opacity=0.85))
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title="Count", template="plotly_white")
    fig.show()


if __name__ == "__main__":
    # 1) Load data
    df = pd.read_csv("/Users/katerina/Documents/risk_analytics/superform_test_data.csv")

    sims, hist_apys = monte_carlo_apy_simulation(df, principal=1000, num_simulations=300, num_days=365, u = 0.99, r=0.1)

        # Plot Monte Carlo paths
    fig = go.Figure()
    for i in range(sims.shape[1]):
        fig.add_trace(go.Scatter(
            y=sims[:, i],
            mode="lines",
            line=dict(width=1, color="rgba(0,0,0,0.1)"),
            showlegend=False
        ))
    
    # Add average
    avg_path = sims.mean(axis=1)
    fig.add_trace(go.Scatter(
        y=avg_path,
        mode="lines",
        line=dict(color="red", width=3),
        name="Average Path"
    ))
    
    fig.update_layout(
        title="Monte Carlo Simulation of Returns (APY via TVL & Base Rate)",
        xaxis_title="Days Ahead",
        yaxis_title="Portfolio Value (USD)",
        template="plotly_white"
    )
    
    fig.show()

    # 2) Run MC + risk metrics
    metrics, sims, daily_hist = monte_carlo_apy_simulation_and_risk(
        df,
        principal=1_000.0,
        num_simulations=1000,
        num_days=365,
        u=0.99,
        r=0.10,
        method="bootstrap",          # 'bootstrap' typically suits stablecoin APY
        risk_free_annual=0.05,       # e.g., 5% T-bill
        omega_hurdle="risk_free",    # compare to T-bill
        alpha=0.05,
        random_state=42
    )

    # 3) See distribution summary
    summary = summarize_metrics(metrics)
    # print("\n--- Metrics summary across simulations ---")
    # print(summary.round(4))

    # 4) visualize distributions
    plot_histogram(metrics["CVaR"], "CVaR (daily, α=5%)", "CVaR")

    
    
    
