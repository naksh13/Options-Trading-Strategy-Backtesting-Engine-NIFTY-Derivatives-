import pandas as pd
import yfinance as yf
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 1. LOAD & PREP MASSIVE OPTIONS DATA
# ==========================================
print("Loading 'nifty_options_5y_perfect.csv' (This may take a moment)...")
df = pd.read_csv("nifty_options_5y_perfect.csv")

# Convert dates
df['DATE'] = pd.to_datetime(df['DATE'])
df['EXPIRY_DT'] = pd.to_datetime(df['EXPIRY_DT'])

# We are trading Call Options (CE). 
# We will Buy them to go Long, and Short them to go Short.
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

df = df.merge(spot, left_on='DATE', right_index=True, how='inner')

# ==========================================
# 3. FILTER FOR ATM & MONTH-END EXPIRY
# ==========================================
print("Filtering for ATM Month-End Options...")

# Find the ATM strike (closest multiple of 50)
df['ATM_STRIKE'] = round(df['Spot_Close'] / 50) * 50
df = df[df['STRIKE_PR'] == df['ATM_STRIKE']]

# Dynamically find Month-End Expiries
monthly_expiries = df.groupby(df['EXPIRY_DT'].dt.to_period('M'))['EXPIRY_DT'].max().unique()
df = df[df['EXPIRY_DT'].isin(monthly_expiries)]

# Sort chronologically and keep the nearest future monthly expiry
df = df.sort_values(['DATE', 'EXPIRY_DT'])
df = df[df['EXPIRY_DT'] >= df['DATE']]
df = df.drop_duplicates(subset=['DATE'], keep='first')

# ==========================================
# 4. STRATEGY LOGIC: EMA 9
# ==========================================
print("Calculating EMA 9 Crossovers...")
df['EMA_9'] = df['Spot_Close'].ewm(span=9, adjust=False).mean()

df['Signal'] = 0

# Bullish Crossover (+1)
df.loc[(df['Spot_Close'] > df['EMA_9']) & (df['Spot_Close'].shift(1) <= df['EMA_9'].shift(1)), 'Signal'] = 1

# Bearish Crossover (-1)
df.loc[(df['Spot_Close'] < df['EMA_9']) & (df['Spot_Close'].shift(1) >= df['EMA_9'].shift(1)), 'Signal'] = -1

# ==========================================
# 5. LONG / SHORT BACKTEST ENGINE
# ==========================================
print("Running Long/Short Backtest Engine...")

trades_list = []
current_position = 0  # 1 for Long, -1 for Short, 0 for Cash
entry_price = 0
entry_date = None

for index, row in df.iterrows():
    is_expiry_day = (row['DATE'] == row['EXPIRY_DT'])
    signal = row['Signal']
    
    # --- 1. HANDLE EXITING TRADES ---
    # Force exit if it's expiry day, OR if the signal flips
    if current_position != 0:
        if is_expiry_day or (current_position == 1 and signal == -1) or (current_position == -1 and signal == 1):
            
            exit_price = row['CLOSE']
            
            # PnL Math depends on if we were Long or Short
            if current_position == 1:
                pnl = (exit_price - entry_price) / entry_price
                trade_type = "Long (Bought Call)"
            else:
                # Shorting PnL: Profit if exit price is lower than entry price
                pnl = (entry_price - exit_price) / entry_price
                trade_type = "Short (Sold Call)"
                
            reason = "Expiry Auto-Squareoff" if is_expiry_day else "EMA Crossover Flip"
            
            trades_list.append({
                'Entry Date': entry_date.strftime('%Y-%m-%d'),
                'Type': trade_type,
                'Entry Premium': round(entry_price, 2),
                'Exit Date': row['DATE'].strftime('%Y-%m-%d'),
                'Exit Premium': round(exit_price, 2),
                'Return (%)': round(pnl * 100, 2),
                'Exit Reason': reason
            })
            
            current_position = 0
            entry_price = 0
            entry_date = None

    # --- 2. HANDLE ENTERING NEW TRADES ---
    # Only enter new trades if it's NOT the expiry day
    if current_position == 0 and not is_expiry_day:
        if signal == 1:
            # Open Long
            entry_price = row['CLOSE']
            entry_date = row['DATE']
            current_position = 1
            
        elif signal == -1:
            # Open Short
            entry_price = row['CLOSE']
            entry_date = row['DATE']
            current_position = -1

# Handle Mark-to-Market for an open trade at the end of the dataset
if current_position != 0:
    current_price = df['CLOSE'].iloc[-1]
    if current_position == 1:
        pnl = (current_price - entry_price) / entry_price
        trade_type = "Long (Bought Call)"
    else:
        pnl = (entry_price - current_price) / entry_price
        trade_type = "Short (Sold Call)"
        
    trades_list.append({
        'Entry Date': entry_date.strftime('%Y-%m-%d'),
        'Type': trade_type,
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
csv_filename = "long_short_trades_log.csv"

if not trade_df.empty:
    trade_df.to_csv(csv_filename, index=False)

    num_trades = len(trade_df)
    winning_trades = len(trade_df[trade_df['Return (%)'] > 0])
    win_rate = (winning_trades / num_trades) * 100
    
    # Split metrics by Long vs Short
    long_trades = trade_df[trade_df['Type'] == "Long (Bought Call)"]
    short_trades = trade_df[trade_df['Type'] == "Short (Sold Call)"]
    
    print("\n" + "="*50)
    print("🏆 LONG/SHORT BACKTEST METRICS (Options Premium)")
    print("="*50)
    print(f"Total Cumulative Return : {trade_df['Return (%)'].sum():.2f}%")
    print(f"Total Trades Executed   : {num_trades}")
    print(f"Overall Win Rate        : {win_rate:.2f}%\n")
    
    print(f"--- LONG TRADES (Buying Calls) ---")
    print(f"Count: {len(long_trades)} | Win Rate: {(len(long_trades[long_trades['Return (%)'] > 0]) / len(long_trades) * 100) if len(long_trades) > 0 else 0:.2f}%")
    print(f"Cumulative Long Return : {long_trades['Return (%)'].sum():.2f}%\n")
    
    print(f"--- SHORT TRADES (Selling Calls) ---")
    print(f"Count: {len(short_trades)} | Win Rate: {(len(short_trades[short_trades['Return (%)'] > 0]) / len(short_trades) * 100) if len(short_trades) > 0 else 0:.2f}%")
    print(f"Cumulative Short Return: {short_trades['Return (%)'].sum():.2f}%")
    
    print("-" * 50)
    print(f"Max Win on a Trade      : {trade_df['Return (%)'].max():.2f}%")
    print(f"Max Loss on a Trade     : {trade_df['Return (%)'].min():.2f}%")
    print("="*50)
    print(f"✅ Full trade log successfully saved to: {csv_filename}\n")
else:
    print("\n[!] No trades were executed. Please check data alignment.")