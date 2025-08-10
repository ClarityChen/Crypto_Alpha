# spike_selector.py

import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

def load_spikes():
    """Load spike alert CSVs and return DataFrames and symbol list."""
    ar = pd.read_csv(
        r"C:\Users\clarity\PycharmProjects\FINS5545\project\projects1&2\results\clean_data\alerts\spikes_return.csv",
        parse_dates=["date"]
    )
    av = pd.read_csv(
        r"C:\Users\clarity\PycharmProjects\FINS5545\project\projects1&2\results\clean_data\alerts\spikes_usd_volume.csv",
        parse_dates=["date"]
    )
    symbols = sorted(set(ar["symbol"]).union(av["symbol"]))
    return ar, av, symbols

def human_format(x, pos):
    """Format large numbers with K/M/B suffixes."""
    if x >= 1e9:
        return f"{x/1e9:.1f}B"
    elif x >= 1e6:
        return f"{x/1e6:.1f}M"
    elif x >= 1e3:
        return f"{x/1e3:.1f}K"
    else:
        return f"{x:.0f}"

def show_dates_and_plot():
    """Show spike dates dialog and plot dual-axis magnitude lines."""
    sym = combo.get()
    if not sym:
        messagebox.showwarning("None", "Please choose one crypto")
        return

    df_ret = ar[ar["symbol"] == sym].copy()
    df_vol = av[av["symbol"] == sym].copy()

    if df_ret.empty and df_vol.empty:
        messagebox.showinfo(sym, "No mutation for the selected crypto.")
        return

    text = []
    if not df_ret.empty:
        dates_ret = df_ret["date"].dt.date.unique().tolist()
        text.append("Return Mutation Date：\n  " + "\n  ".join(map(str, dates_ret)))
    else:
        text.append("Return No Mutation")
    if not df_vol.empty:
        dates_vol = df_vol["date"].dt.date.unique().tolist()
        text.append("\nVolume Mutation Date：\n  " + "\n  ".join(map(str, dates_vol)))
    else:
        text.append("\nVolume No Mutation。")

    messagebox.showinfo(f"Mutation Date of {sym} ", "\n".join(text))

    # Plot
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Return on left axis
    if not df_ret.empty:
        ax1.plot(
            df_ret["date"], df_ret["return"],
            marker='o', linestyle='-',
            color='red', label='Return Spike'
        )
        ax1.set_ylim(-2, df_ret["return"].max() * 1.1)
    else:
        ax1.text(0.5, 0.5, "No return spikes", transform=ax1.transAxes,
                 ha='center', va='center', color='red')
        ax1.set_ylim(-2, 1)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Return", color='red')
    ax1.tick_params(axis='y', colors='red')

    # Volume on right axis
    ax2 = ax1.twinx()
    if not df_vol.empty:
        ax2.plot(
            df_vol["date"], df_vol["usd_volume"],
            marker='o', linestyle='-',
            color='blue', label='Volume Spike'
        )
        ax2.set_ylim(0, df_vol["usd_volume"].max() * 1.1)
    else:
        ax2.text(0.5, 0.5, "No volume spikes", transform=ax2.transAxes,
                 ha='center', va='center', color='blue')
        ax2.set_ylim(0, 1)
    ax2.set_ylabel("Volume", color='blue')
    ax2.tick_params(axis='y', colors='blue')
    # Format volume axis labels
    ax2.yaxis.set_major_formatter(FuncFormatter(human_format))

    fig.autofmt_xdate()
    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
    plt.title(f"{sym} Mutation Level Line Plot")
    plt.tight_layout()
    plt.show()

def on_keyrelease(event):
    """Filter combobox options based on typed prefix."""
    value = combo.get().strip().lower()
    if value == "":
        data = symbols
    else:
        data = [s for s in symbols if s.lower().startswith(value)]
    combo['values'] = data

if __name__ == "__main__":
    ar, av, symbols = load_spikes()

    root = tk.Tk()
    root.title("Crypto Spike Lookup")

    frm = ttk.Frame(root, padding=20)
    frm.pack()

    ttk.Label(frm, text="Please Choose/Enter Crypto").grid(row=0, column=0, sticky="w")
    combo = ttk.Combobox(frm, values=symbols, state="normal", width=20)
    combo.grid(row=0, column=1, padx=5)
    combo.bind('<KeyRelease>', on_keyrelease)
    if symbols:
        combo.set(symbols[0])

    btn = ttk.Button(frm, text="Check Mutation Date and Plot", command=show_dates_and_plot)
    btn.grid(row=1, column=0, columnspan=2, pady=10)

    root.mainloop()

