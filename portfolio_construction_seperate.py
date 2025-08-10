import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from scipy.optimize import minimize
from tqdm import tqdm
from matplotlib.dates import DateFormatter

# --- Configure Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# --- File Path Settings ---
PROJECT_ROOT = Path(r"C:\Users\clarity\PycharmProjects\FINS5545\project")
CRYPTO_DATA_PATH = PROJECT_ROOT / "projects1&2/results/clean_data/stage_2_crypto_data.csv"
SENTIMENT_DATA_PATH = PROJECT_ROOT / "project3/news_clean_data/clean_news_timeseries.csv"
FIG_DIR = PROJECT_ROOT / "results/figures_by_strategy/"

# Ensure the output directory exists
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_and_merge_data(crypto_path: Path, sentiment_path: Path) -> pd.DataFrame:
    """Load and merge data"""
    logging.info("Loading data...")
    df_crypto = pd.read_csv(crypto_path, parse_dates=['date'])
    df_sentiment = pd.read_csv(sentiment_path, parse_dates=['date'])
    df_sentiment_daily = df_sentiment.groupby('date')['compound'].mean().reset_index()
    df_sentiment_daily.rename(columns={'compound': 'market_sentiment'}, inplace=True)
    df_merged = pd.merge(df_crypto, df_sentiment_daily, on='date', how='left')
    df_merged['market_sentiment'] = df_merged['market_sentiment'].ffill()
    df_merged.sort_values(by=['symbol', 'date'], inplace=True)
    logging.info("Data loading and merging complete.")
    return df_merged


def run_backtest(df: pd.DataFrame, strategies: dict) -> pd.DataFrame:
    """Run the backtesting engine"""
    logging.info("Running backtest for all strategies...")
    dates = sorted(df['date'].unique())
    all_returns = []

    for i in tqdm(range(1, len(dates)), desc="Running Backtest"):
        current_date, prev_date = dates[i], dates[i - 1]
        data_for_weighting = df[df['date'] == prev_date].copy()
        data_for_returns = df[df['date'] == current_date][['symbol', 'return']].set_index('symbol')

        if data_for_weighting.empty or data_for_returns.empty:
            continue

        daily_returns = {'date': current_date}
        for name, func in strategies.items():
            try:
                weights = func(data_for_weighting)
                if weights is None or weights.empty:
                    daily_returns[name] = 0
                    continue
                combined = pd.concat([weights, data_for_returns], axis=1).dropna()
                daily_returns[name] = (combined['weights'] * combined['return']).sum()
            except Exception as e:
                logging.warning(f"Error calculating strategy {name} on date {current_date}: {e}")
                daily_returns[name] = 0
        all_returns.append(daily_returns)

    logging.info("Backtest complete.")
    return pd.DataFrame(all_returns).set_index('date')


# --- Data Preparation for Portfolio Optimization ---

def get_optimization_inputs(data: pd.DataFrame, lookback_days: int):
    """Prepare inputs for optimization models: expected returns and covariance matrix"""
    end_date = data['date'].iloc[0]
    start_date = end_date - pd.Timedelta(days=lookback_days)
    historical_data = main_df[(main_df['date'] >= start_date) & (main_df['date'] < end_date)]

    pivot_returns = historical_data.pivot_table(index='date', columns='symbol', values='return').dropna(axis=1,
                                                                                                        how='any')

    if pivot_returns.shape[0] < 20 or pivot_returns.shape[1] < 2:  # Requires sufficient data
        return None, None

    mean_returns = pivot_returns.mean()
    cov_matrix = pivot_returns.cov()

    return mean_returns, cov_matrix


# --- Portfolio Construction Functions ---

# --- Strategy-Driven Portfolios ---
def equal_weighted_portfolio(data: pd.DataFrame) -> pd.Series:
    """Equal-weighted portfolio"""
    valid_assets = data.dropna(subset=['return'])['symbol'].unique()
    if len(valid_assets) == 0: return None
    return pd.Series(1 / len(valid_assets), index=valid_assets, name='weights')


def min_variance_portfolio(data: pd.DataFrame) -> pd.Series:
    """Minimum variance portfolio"""
    mean_returns, cov_matrix = get_optimization_inputs(data, 180)
    if cov_matrix is None: return None
    n_assets = len(cov_matrix)
    if n_assets == 0: return None

    def objective(weights):
        return weights.T @ cov_matrix @ weights

    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bounds = tuple((0, 1) for _ in range(n_assets))
    initial_weights = np.array([1 / n_assets] * n_assets)
    result = minimize(objective, initial_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    if not result.success: return equal_weighted_portfolio(data.loc[data.symbol.isin(cov_matrix.columns)])
    return pd.Series(result.x, index=cov_matrix.columns, name='weights')


def max_sharpe_ratio_portfolio(data: pd.DataFrame) -> pd.Series:
    """Maximum Sharpe ratio portfolio"""
    mean_returns, cov_matrix = get_optimization_inputs(data, 180)
    if mean_returns is None: return None
    n_assets = len(mean_returns)
    if n_assets == 0: return None

    def neg_sharpe(weights):
        p_ret = np.sum(mean_returns * weights)
        p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        if p_vol < 1e-8: return 0
        return -p_ret / p_vol

    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bounds = tuple((0, 1) for _ in range(n_assets))
    initial_weights = np.array([1 / n_assets] * n_assets)
    result = minimize(neg_sharpe, initial_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    if not result.success: return equal_weighted_portfolio(data.loc[data.symbol.isin(cov_matrix.columns)])
    return pd.Series(result.x, index=mean_returns.index, name='weights')


def risk_parity_portfolio(data: pd.DataFrame) -> pd.Series:
    """Risk parity portfolio"""
    mean_returns, cov_matrix = get_optimization_inputs(data, 180)
    if cov_matrix is None: return None
    n_assets = len(cov_matrix)
    if n_assets == 0: return None

    def risk_contribution_objective(weights):
        portfolio_vol = np.sqrt(weights.T @ cov_matrix @ weights)
        if portfolio_vol < 1e-8: return np.inf
        risk_contributions = (weights * (cov_matrix @ weights)) / portfolio_vol
        risk_contributions_np = risk_contributions.to_numpy()
        total_risk_contribution_diff = np.sum((risk_contributions_np[:, np.newaxis] - risk_contributions_np) ** 2)
        return total_risk_contribution_diff

    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bounds = tuple((0, 1) for _ in range(n_assets))
    initial_weights = np.array([1 / n_assets] * n_assets)
    result = minimize(risk_contribution_objective, initial_weights, method='SLSQP', bounds=bounds,
                      constraints=constraints)
    if not result.success: return inverse_volatility_portfolio(data)  # Fallback
    return pd.Series(result.x, index=cov_matrix.columns, name='weights')


# --- Factor-Based Portfolios ---
def momentum_portfolio(data: pd.DataFrame, lookback: int = 28) -> pd.Series:
    """Momentum factor portfolio (Long/Short)"""
    factor_col = f'momentum_{lookback}'
    if factor_col not in data.columns: return None
    data = data.dropna(subset=[factor_col]).copy()
    if len(data) < 5: return None
    data['quintile'] = pd.qcut(data[factor_col], 5, labels=False, duplicates='drop')
    longs = data[data['quintile'] == 4]
    shorts = data[data['quintile'] == 0]
    if longs.empty or shorts.empty: return None
    long_weights = pd.Series(1 / len(longs), index=longs['symbol'])
    short_weights = pd.Series(-1 / len(shorts), index=shorts['symbol'])
    return pd.concat([long_weights, short_weights]).rename('weights')


def low_volatility_portfolio(data: pd.DataFrame) -> pd.Series:
    """Low Volatility factor portfolio (Long Only)"""
    factor_col = 'volatility_28'
    if factor_col not in data.columns: return None
    data = data.dropna(subset=[factor_col]).copy()
    if len(data) < 5: return None
    data['quintile'] = pd.qcut(data[factor_col], 5, labels=False, duplicates='drop')
    longs = data[data['quintile'] == 0]  # Lowest volatility quintile
    if longs.empty: return None
    return pd.Series(1 / len(longs), index=longs['symbol'], name='weights')


def high_volatility_portfolio(data: pd.DataFrame) -> pd.Series:
    """High Volatility factor portfolio (Long Only)"""
    factor_col = 'volatility_28'
    if factor_col not in data.columns: return None
    data = data.dropna(subset=[factor_col]).copy()
    if len(data) < 5: return None
    data['quintile'] = pd.qcut(data[factor_col], 5, labels=False, duplicates='drop')
    longs = data[data['quintile'] == 4]  # Highest volatility quintile
    if longs.empty: return None
    return pd.Series(1 / len(longs), index=longs['symbol'], name='weights')


def volume_shock_portfolio(data: pd.DataFrame) -> pd.Series:
    """Volume Shock factor portfolio (Long Only)"""
    factor_col = 'v_28d'
    if factor_col not in data.columns: return None
    data = data.dropna(subset=[factor_col]).copy()
    if len(data) < 5: return None
    data['quintile'] = pd.qcut(data[factor_col], 5, labels=False, duplicates='drop')
    longs = data[data['quintile'] == 4]  # Highest volume shock quintile
    if longs.empty: return None
    return pd.Series(1 / len(longs), index=longs['symbol'], name='weights')


def inverse_volatility_portfolio(data: pd.DataFrame) -> pd.Series:
    """Inverse volatility weighted portfolio (used as a fallback)"""
    vol_col = 'volatility_28'
    if vol_col not in data.columns: return None
    data = data.dropna(subset=[vol_col]).copy()
    data = data[data[vol_col] > 0]
    if data.empty: return None
    inv_vol = 1 / data[vol_col]
    weights = inv_vol / inv_vol.sum()
    return pd.Series(weights.values, index=data['symbol'], name='weights')


# --- Results Analysis and Plotting ---

def calculate_max_drawdown(returns: pd.Series) -> float:
    """Calculate maximum drawdown"""
    cum_returns = (1 + returns).cumprod()
    peak = cum_returns.expanding(min_periods=1).max()
    return ((cum_returns - peak) / peak).min()


def plot_efficient_frontier(portfolio_returns: pd.DataFrame, fig_dir: Path):
    """Plot the efficient frontier"""
    logging.info("Generating efficient frontier plot...")
    df = main_df.pivot_table(index='date', columns='symbol', values='return').dropna(axis=1, how='all')
    if df.shape[1] < 2:
        logging.warning("Not enough assets to plot efficient frontier.")
        return

    mean_returns = df.mean() * 365
    cov_matrix = df.cov() * 365

    num_portfolios = 25000
    results = np.zeros((3, num_portfolios))

    for i in tqdm(range(num_portfolios), desc="Simulating random portfolios"):
        weights = np.random.random(len(mean_returns))
        weights /= np.sum(weights)
        portfolio_return = np.sum(mean_returns * weights) * 100
        portfolio_stddev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * 100
        results[0, i] = portfolio_return
        results[1, i] = portfolio_stddev
        results[2, i] = portfolio_return / portfolio_stddev if portfolio_stddev > 0 else 0

    plt.figure(figsize=(12, 8))
    plt.scatter(results[1, :], results[0, :], c=results[2, :], cmap='viridis', marker='o', s=10, alpha=0.3)
    plt.colorbar(label='Sharpe Ratio')

    stats = pd.DataFrame()
    stats['Return'] = portfolio_returns.mean() * 365 * 100
    stats['Volatility'] = portfolio_returns.std() * np.sqrt(365) * 100

    plt.scatter(stats['Volatility'], stats['Return'], marker='*', color='red', s=200, label='Backtested Strategies')
    for label, x, y in zip(stats.index, stats['Volatility'], stats['Return']):
        plt.annotate(label, xy=(x, y), xytext=(5, -5), textcoords='offset points',
                     ha='left', va='top', bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5))

    plt.title('Efficient Frontier and Strategy Performance', fontsize=18)
    plt.xlabel('Annualized Volatility (%)', fontsize=12)
    plt.ylabel('Annualized Return (%)', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(fig_dir / 'efficient_frontier_comparison.png')
    plt.close()
    logging.info(f"Plot saved: {fig_dir / 'efficient_frontier_comparison.png'}")


def analyze_and_plot_results(portfolio_returns: pd.DataFrame, fig_dir: Path):
    """Calculate performance metrics and generate a rich set of plots for all strategies"""
    logging.info("Analyzing results and generating plots...")
    portfolio_returns = portfolio_returns.loc[:, (portfolio_returns != 0).any(axis=0)]
    if portfolio_returns.empty:
        logging.error("All strategies have zero returns, cannot generate plots.")
        return

    sns.set_theme(style="whitegrid")

    # --- 1. Performance Metrics Calculation ---
    stats = pd.DataFrame(index=portfolio_returns.columns)
    stats['Annualized Return (%)'] = portfolio_returns.mean() * 365 * 100
    stats['Annualized Volatility (%)'] = portfolio_returns.std() * np.sqrt(365) * 100
    stats['Annualized Sharpe Ratio'] = stats['Annualized Return (%)'] / stats['Annualized Volatility (%)']
    stats['Max Drawdown (%)'] = portfolio_returns.apply(calculate_max_drawdown) * 100
    logging.info("\n--- Portfolio Performance Statistics ---\n%s\n----------------------------------\n", stats.round(2))

    # --- 2. Combined Plots for Comparison ---
    palette = sns.color_palette("husl", len(portfolio_returns.columns))
    plt.figure(figsize=(14, 8))
    cumulative_returns = (1 + portfolio_returns).cumprod()
    for i, col in enumerate(cumulative_returns.columns):
        plt.plot(cumulative_returns.index, cumulative_returns[col], label=col, color=palette[i])
    plt.title('All Strategies: Cumulative Returns', fontsize=16)
    plt.ylabel('Cumulative Return')
    plt.xlabel('Date')
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(fig_dir / 'all_strategies_cumulative_returns.png')
    plt.close()

    monthly_returns_all = portfolio_returns.resample('M').apply(lambda x: (1 + x).prod() - 1) * 100
    plt.figure(figsize=(20, 8))
    # Set annot=False to remove numbers from heatmap cells
    ax = sns.heatmap(monthly_returns_all.T, annot=False, cmap="vlag", center=0, linewidths=.5)
    ax.set_xticklabels([d.strftime('%Y-%m') if d.month in [1, 4, 7, 10] else '' for d in monthly_returns_all.index], rotation=45, ha='right')

    plt.title('All Strategies: Monthly Returns (%)', fontsize=16)
    plt.tight_layout()
    plt.savefig(fig_dir / 'all_strategies_monthly_heatmap.png')
    plt.close()

    plot_efficient_frontier(portfolio_returns, fig_dir)

    # --- 3. (NEW) Individual Plots for Each Strategy ---
    logging.info("Generating individual plots for each strategy...")
    for strategy_name in portfolio_returns.columns:
        strategy_return_series = portfolio_returns[strategy_name]

        # a) Individual Cumulative Return
        plt.figure(figsize=(12, 7))
        (1 + strategy_return_series).cumprod().plot(linewidth=2)
        plt.title(f'{strategy_name}: Cumulative Return', fontsize=16)
        plt.ylabel('Cumulative Return')
        plt.xlabel('Date')
        plt.grid(True, which="both", ls="--", linewidth=0.5)
        plt.tight_layout()
        plt.savefig(fig_dir / f'{strategy_name}_cumulative_returns.png')
        plt.close()

        # b) Individual Drawdown Plot
        plt.figure(figsize=(12, 7))
        cum_returns = (1 + strategy_return_series).cumprod()
        peak = cum_returns.expanding(min_periods=1).max()
        drawdown = (cum_returns - peak) / peak * 100
        plt.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
        plt.plot(drawdown.index, drawdown, color='red', linewidth=1)
        plt.title(f'{strategy_name}: Historical Drawdown', fontsize=16)
        plt.ylabel('Drawdown (%)')
        plt.xlabel('Date')
        plt.grid(True, which="both", ls="--", linewidth=0.5)
        plt.tight_layout()
        plt.savefig(fig_dir / f'{strategy_name}_drawdown.png')
        plt.close()

        # c) Individual Monthly Returns Bar Chart
        plt.figure(figsize=(12, 7))
        monthly_returns = strategy_return_series.resample('M').apply(lambda x: (1 + x).prod() - 1) * 100
        colors = ['green' if x >= 0 else 'red' for x in monthly_returns]
        monthly_returns.plot(kind='bar', color=colors, alpha=0.7)
        plt.title(f'{strategy_name}: Monthly Returns', fontsize=16)
        plt.ylabel('Return (%)')
        plt.xlabel('Month')
        x_labels = [d.strftime('%Y-%m') for d in monthly_returns.index]
        plt.xticks(ticks=range(len(x_labels)), labels=x_labels, rotation=90)
        plt.grid(axis='y', linestyle='--', linewidth=0.5)
        plt.tight_layout()
        plt.savefig(fig_dir / f'{strategy_name}_monthly_returns.png')
        plt.close()

    logging.info("Individual strategy plots generation complete.")


if __name__ == '__main__':
    main_df = load_and_merge_data(CRYPTO_DATA_PATH, SENTIMENT_DATA_PATH)

    # Define all strategies to be backtested
    strategies_to_run = {
        # Strategy-Driven
        'Equal_Weighted': equal_weighted_portfolio,
        'Minimum_Variance': min_variance_portfolio,
        'Max_Sharpe_Ratio': max_sharpe_ratio_portfolio,
        'Risk_Parity': risk_parity_portfolio,
        # Factor-Based
        'Momentum_Factor': momentum_portfolio,
        'Low_Volatility_Factor': low_volatility_portfolio,
        'High_Volatility_Factor': high_volatility_portfolio,
        'Volume_Shock_Factor': volume_shock_portfolio,
    }

    # Run the backtest
    portfolio_returns = run_backtest(main_df, strategies_to_run)

    # Analyze and plot results
    if not portfolio_returns.empty:
        analyze_and_plot_results(portfolio_returns, FIG_DIR)
    else:
        logging.error("Backtest produced no return data, analysis cannot be performed.")

    logging.info("All processes completed.")
