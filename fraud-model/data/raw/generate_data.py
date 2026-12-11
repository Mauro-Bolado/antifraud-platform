"""Synthetic Pix-style transaction generator for fraud detection.

All data is fictional. The fraud patterns are design assumptions
(account takeover, "mule" accounts, transaction bursts), not real data.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_customers(n, rng):
    return pd.DataFrame({
        "customer_id": np.arange(n),
        "account_age_days": rng.integers(5, 3650, n),
        "avg_amount": rng.lognormal(mean=4.2, sigma=0.7, size=n),  # usual ticket size (BRL)
        "tx_per_month": rng.integers(2, 60, n),
        "uses_web": rng.random(n) < 0.15,
    })


def generate_transactions(n_customers, n_tx, fraud_rate, seed):
    rng = np.random.default_rng(seed)
    customers = generate_customers(n_customers, rng)

    # More active customers generate more transactions
    weights = customers["tx_per_month"].to_numpy(dtype=float)
    cid = rng.choice(customers["customer_id"], size=n_tx, p=weights / weights.sum())
    df = customers.set_index("customer_id").loc[cid].reset_index()

    # Fraud probability depends on risk factors, not on pure chance
    n_fraud = int(n_tx * fraud_rate)
    risk = rng.random(n_tx) * 0.3 + (df["account_age_days"] < 60) * 0.4
    is_fraud = np.zeros(n_tx, dtype=bool)
    is_fraud[np.argsort(-risk)[:n_fraud]] = True
    # Shuffle so it isn't trivial: part of the fraud hits "normal" customers
    swap = rng.random(n_tx) < 0.5
    is_fraud = np.where(swap, rng.permutation(is_fraud), is_fraud)

    f = is_fraud
    n = n_tx

    # Date and time: legitimate follows daytime hours; fraud leans toward late night
    days = rng.integers(0, 90, n)
    hour_legit = np.clip(rng.normal(14, 4.5, n), 0, 23.99)
    hour_fraud = rng.choice([0, 1, 2, 3, 4, 5, 22, 23], size=n)
    hour = np.where(f & (rng.random(n) < 0.7), hour_fraud, hour_legit).astype(int)
    minute = rng.integers(0, 60, n)
    ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(days, "D") \
        + pd.to_timedelta(hour, "h") + pd.to_timedelta(minute, "m")

    # Amount: legitimate ~ usual ticket; fraud: higher relative to the usual ticket
    ratio_legit = rng.lognormal(0, 0.6, n)
    ratio_fraud = rng.lognormal(1.6, 0.9, n)
    amount_ratio = np.where(f, ratio_fraud, ratio_legit)
    amount = (df["avg_amount"].to_numpy() * amount_ratio).round(2)

    # Behavioral signals (with deliberate overlap between classes)
    new_device = np.where(f, rng.random(n) < 0.65, rng.random(n) < 0.04)
    new_recipient = np.where(f, rng.random(n) < 0.85, rng.random(n) < 0.25)
    recip_age = np.where(
        f & (rng.random(n) < 0.6),
        rng.integers(0, 45, n),       # recently opened "mule" accounts
        rng.integers(0, 3650, n),
    )
    tx_last_1h = np.where(f, rng.poisson(2.2, n), rng.poisson(0.25, n))
    geo_km = np.where(f, rng.exponential(220, n), rng.exponential(12, n)).round(1)
    drain = np.where(f, rng.beta(5, 2, n), rng.beta(1.2, 8, n)).round(3)  # share of balance sent

    key_type = rng.choice(["cpf", "phone", "email", "random_key"], size=n,
                          p=[0.35, 0.40, 0.10, 0.15])
    channel = np.where(df["uses_web"].to_numpy() | (f & (rng.random(n) < 0.25)), "web", "app")

    out = pd.DataFrame({
        "transaction_id": np.arange(n),
        "timestamp": ts,
        "customer_id": df["customer_id"],
        "amount": amount,
        "customer_avg_amount": df["avg_amount"].round(2),
        "amount_ratio": (amount / df["avg_amount"]).round(3),
        "hour": hour,
        "key_type": key_type,
        "channel": channel,
        "customer_account_age_days": df["account_age_days"],
        "recipient_account_age_days": recip_age,
        "is_new_recipient": new_recipient.astype(int),
        "is_new_device": new_device.astype(int),
        "tx_last_1h": tx_last_1h,
        "geo_distance_km": geo_km,
        "balance_fraction_sent": drain,
        "is_fraud": f.astype(int),
    })

    # Label noise: ~1.5% of fraud goes undetected (labeled as legitimate)
    noise = f & (rng.random(n) < 0.015)
    out.loc[noise, "is_fraud"] = 0
    out = out.sort_values("timestamp").reset_index(drop=True)
    out["transaction_id"] = np.arange(len(out))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--customers", type=int, default=20_000)
    p.add_argument("--transactions", type=int, default=300_000)
    p.add_argument("--fraud-rate", type=float, default=0.008)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="data/raw/transactions.csv")
    args = p.parse_args()

    df = generate_transactions(args.customers, args.transactions, args.fraud_rate, args.seed)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"{len(df):,} transactions -> {path}")
    print(f"Fraud rate: {df['is_fraud'].mean():.3%}")