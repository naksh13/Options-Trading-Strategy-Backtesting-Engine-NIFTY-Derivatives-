import pandas as pd
import yfinance as yf
import numpy as np
import warnings

# Suppress pandas chained assignment warnings for cleaner output
warnings.filterwarnings('ignore')

# ==========================================
# 1. LOAD & PREP MASSIVE OPTIONS DATA
# ==========================================
print("Loading 'nifty_options_5y_perfect.csv' (This may take a moment)...")
df = pd.read_csv("nifty_options_5y_perfect.csv")

# Convert dates to proper datetime objects
df['DATE'] = pd.to_datetime(df['DATE'])
df['EXPIRY_DT'] = pd.to_datetime(df['EXPIRY_DT'])

# We only want Call Options (CE) for a long-only EMA strategy
df = df[df['OPTION_TYP'] == 'CE']

# ==========================================
# 2. LOAD NIFTY SPOT DATA 
# ==========================================
print("Fetching Spot Data to identify ATM Strikes...")
spot = yf.download("^NSEI", start=df['DATE'].min(), end=df['DATE'].max() + pd.Timedelta(days=5), progress=False)

if isinstance(spot.columns, pd.MultiIndex):
    spot.columns = spot.columns.get_level_values(0)
    
spot = spot[['Close']].rename(columns={'Close': 'Spot_Close'})
spot.index = pd.to_datetime(spot.index)

# Merge Spot price into the options data based on the Date
df = df.merge(spot, left_on='DATE', right_index=True, how='inner')

# ==========================================
# 3. FILTER FOR ATM & MONTH-END EXPIRY
# ==========================================
print("Filtering for At-The-Money (ATM) Month-End Options...")

# Find the ATM strike (closest multiple of 50 to the Spot Close)
df['ATM_STRIKE'] = round(df['Spot_Close'] / 50) * 50
df = df[df['STRIKE_PR'] == df['ATM_STRIKE']]

# Dynamically find Month-End Expiries (The max expiry date for every month)
monthly_expiries = df.groupby(df['EXPIRY_DT'].dt.to_period('M'))['EXPIRY_DT'].max().unique()
df = df[df['EXPIRY_DT'].isin(monthly_expiries)]

# Sort chronologically
df = df.sort_values(['DATE', 'EXPIRY_DT'])

# For each trading day, keep only the nearest future monthly expiry
df = df[df['EXPIRY_DT'] >= df['DATE']]
df = df.drop_duplicates(subset=['DATE'], keep='first')

# ==========================================
# 4. STRATEGY LOGIC: EMA 9
# ==========================================
print("Applying EMA 9 Crossover Strategy...")

# Calculate EMA 9 on Spot Close (Standard for Index Options direction)
df['EMA_9'] = df['Spot_Close'].ewm(span=9, adjust=False).mean()

df['Signal'] = 0
df['Position'] = 0

# LONG (+1): Spot crosses strictly above EMA 9
df.loc[(df['Spot_Close'] > df['EMA_9']) & (df['Spot_Close'].shift(1) <= df['EMA_9'].shift(1)), 'Signal'] = 1

# EXIT (-1): Spot crosses strictly below EMA 9
df.loc[(df['Spot_Close'] < df['EMA_9']) & (df['Spot_Close'].shift(1) >= df['EMA_9'].shift(1)), 'Signal'] = -1

# FORCE EXIT (-1): If today is the Expiry Date
df.loc[df['DATE'] == df['EXPIRY_DT'], 'Signal'] = -1

# Track if we are holding a position
df['Position'] = np.where(df['Spot_Close'] > df['EMA_9'], 1, 0)
df.loc[df['DATE'] >= df['EXPIRY_DT'], 'Position'] = 0 # Drop to 0 on expiry

# ==========================================
# 5. BACKTEST ENGINE
# ==========================================
print("Running Backtest Engine...")

trades_list = []
entry_price = 0
entry_date = None

for index, row in df.iterrows():
    # Execute Entry
    if row['Signal'] == 1 and entry_price == 0:
        entry_price = row['CLOSE'] # Buy at the Option's Closing Premium
        entry_date = row['DATE']
        
    # Execute Exit
    elif row['Signal'] == -1 and entry_price != 0:
        exit_price = row['CLOSE']
        pnl = (exit_price - entry_price) / entry_price
        
        reason = "Expiry Auto-Squareoff" if row['DATE'] == row['EXPIRY_DT'] else "EMA Crossover"
        
        trades_list.append({
            'Entry Date': entry_date.strftime('%Y-%m-%d'),
            'Entry Premium': round(entry_price, 2),
            'Exit Date': row['DATE'].strftime('%Y-%m-%d'),
            'Exit Premium': round(exit_price, 2),
            'Return (%)': round(pnl * 100, 2),
            'Exit Reason': reason
        })
        
        # Reset trade parameters
        entry_price = 0
        entry_date = None

# Handle a trade that is still open at the end of 5 years
if entry_price != 0:
    current_price = df['CLOSE'].iloc[-1]
    pnl = (current_price - entry_price) / entry_price
    trades_list.append({
        'Entry Date': entry_date.strftime('%Y-%m-%d'),
        'Entry Premium': round(entry_price, 2),
        'Exit Date': df['DATE'].iloc[-1].strftime('%Y-%m-%d'),
        'Exit Premium': round(current_price, 2),
        'Return (%)': round(pnl * 100, 2),
        'Exit Reason': "Open (Mark-to-Market)"
    })

trade_df = pd.DataFrame(trades_list)

# ==========================================
# 6. EXPORT LOG & DISPLAY METRICS
# ==========================================
csv_filename = "executed_trades_log.csv"

if not trade_df.empty:
    trade_df.to_csv(csv_filename, index=False)

    num_trades = len(trade_df)
    winning_trades = len(trade_df[trade_df['Return (%)'] > 0])
    win_rate = (winning_trades / num_trades) * 100
    
    # Calculate Total Cumulative Return (Sum of all trade percentages assuming fixed 1-lot trading)
    total_cumulative_return = trade_df['Return (%)'].sum()
    
    print("\n" + "="*50)
    print("🏆 BACKTEST METRICS REPORT (Options Premium Data)")
    print("="*50)
    print(f"Total Cumulative Return : {total_cumulative_return:.2f}%")
    print(f"Total Trades Executed   : {num_trades}")
    print(f"Winning Trades          : {winning_trades}")
    print(f"Win Rate                : {win_rate:.2f}%")
    print("-" * 50)
    print(f"Average Return per Trade: {trade_df['Return (%)'].mean():.2f}%")
    print(f"Max Win on a Trade      : {trade_df['Return (%)'].max():.2f}%")
    print(f"Max Loss on a Trade     : {trade_df['Return (%)'].min():.2f}%")
    print("="*50)
    print(f"✅ Full trade log successfully saved to: {csv_filename}\n")
else:
    print("\n[!] No trades were executed. Please check data alignment.")