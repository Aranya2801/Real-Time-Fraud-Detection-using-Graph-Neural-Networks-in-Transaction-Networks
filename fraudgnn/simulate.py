"""Transaction network simulator.

Generates accounts (customers, merchants, plus accounts controlled by
fraudsters) and a stream of timestamped transactions between them. Three
fraud patterns are injected on top of ordinary traffic:

  1. mule rings     - compromised customers push money into a small ring of
                      mule accounts, the ring layers it between members, and
                      a cash-out account sends it to a crypto exchange.
  2. card testing   - a stolen card is tried on many online merchants with tiny
                      amounts, followed by one or two large purchases.
  3. collusion      - a group of accounts makes repeated round-amount purchases
                      at a fake merchant they control (bust-out pattern).

The patterns are written so that per-transaction features are only partly
informative. Mules also buy groceries, some legit customers send bursts of
round-amount P2P transfers (splitting rent), and new legit accounts open
throughout the period, so "young account" is not a giveaway on its own.

Time is in seconds from the start of the simulation. Labels are per
transaction (is_fraud) with the pattern id kept for analysis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

DAY = 86400.0
HOUR = 3600.0

# merchant categories: (name, mean log amount, share of merchants)
CATEGORIES = [
    ("grocery", 3.2, 0.30),
    ("restaurant", 3.4, 0.25),
    ("online", 3.6, 0.25),
    ("electronics", 5.0, 0.10),
    ("travel", 5.5, 0.08),
    ("exchange", 5.5, 0.02),
]

PATTERN_NAMES = {0: "legit", 1: "mule_ring", 2: "card_testing", 3: "collusion"}


@dataclass
class SimConfig:
    n_customers: int = 4000
    n_merchants: int = 300
    n_days: int = 60
    n_communities: int = 120
    purchase_rate: float = 1.2  # mean purchases per customer per day
    p2p_rate: float = 0.2  # mean P2P transfers per customer per day
    late_joiner_frac: float = 0.15  # legit customers that open mid-period
    late_merchant_frac: float = 0.15  # merchants that open mid-period
    rent_split_prob: float = 0.004  # per customer-day, burst of round P2P transfers
    micro_burst_prob: float = 0.003  # per customer-day, burst of small online purchases
    recruited_mule_frac: float = 0.5  # mules that are old, real accounts
    hub_frac: float = 0.03  # landlords, small traders, crypto investors: legit accounts that look like mules
    n_rings: int = 8
    ring_victims_per_day: float = 1.5
    card_tests_per_day: float = 1.5
    n_collusion_groups: int = 5
    seed: int = 7


class _Builder:
    def __init__(self):
        self.cols = {k: [] for k in ("src", "dst", "ts", "amount", "channel", "new_device", "pattern")}

    def add(self, src, dst, ts, amount, channel, new_device, pattern):
        n = np.size(ts)
        for k, v in (("src", src), ("dst", dst), ("ts", ts), ("amount", amount),
                     ("channel", channel), ("new_device", new_device), ("pattern", pattern)):
            self.cols[k].append(np.broadcast_to(np.asarray(v), (n,)).copy())

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame({k: np.concatenate(v) for k, v in self.cols.items()})
        df["amount"] = df["amount"].round(2).clip(lower=0.5)
        df["is_fraud"] = (df["pattern"] > 0).astype(np.int8)
        df = df.sort_values("ts", kind="stable").reset_index(drop=True)
        df.insert(0, "txn_id", np.arange(len(df)))
        return df


def _hours(rng, n):
    """Time of day in seconds: mostly afternoon/evening."""
    h = np.where(rng.random(n) < 0.45, rng.normal(13, 3, n), rng.normal(19.5, 2.5, n))
    return np.clip(h, 0, 23.99) * HOUR


def simulate(cfg: SimConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (accounts, transactions)."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    C, M, D = cfg.n_customers, cfg.n_merchants, cfg.n_days

    # ---------------- accounts ----------------
    kind, open_ts, role = [], [], []
    cust_open = -rng.uniform(30, 3000, C) * DAY
    late = rng.random(C) < cfg.late_joiner_frac
    cust_open[late] = rng.uniform(0, D - 5, late.sum()) * DAY
    kind += ["customer"] * C
    open_ts += list(cust_open)
    role += ["legit"] * C
    community = rng.integers(0, cfg.n_communities, C)
    activity = rng.gamma(2.0, cfg.purchase_rate / 2.0, C)
    p2p_activity = rng.gamma(1.5, cfg.p2p_rate / 1.5, C)

    cat_idx = rng.choice(len(CATEGORIES), M, p=[c[2] for c in CATEGORIES])
    merchant_ids = np.arange(C, C + M)
    kind += ["merchant"] * M
    merch_open = -rng.uniform(100, 4000, M) * DAY
    late_m = rng.random(M) < cfg.late_merchant_frac
    merch_open[late_m] = rng.uniform(0, D - 10, late_m.sum()) * DAY
    open_ts += list(merch_open)
    role += ["legit"] * M
    merch_mu = np.array([CATEGORIES[c][1] for c in cat_idx]) + rng.normal(0, 0.2, M)
    popularity = 1.0 / np.arange(1, M + 1) ** 0.9
    popularity = rng.permutation(popularity)
    popularity /= popularity.sum()
    favourites = rng.choice(M, (C, 5), p=popularity)
    online = merchant_ids[cat_idx == 2]
    electronics = merchant_ids[cat_idx == 3]
    exchanges = merchant_ids[cat_idx == 5]
    if len(exchanges) == 0:
        exchanges = merchant_ids[:1]

    next_id = C + M

    def new_accounts(n, k, opened, r):
        nonlocal next_id
        ids = np.arange(next_id, next_id + n)
        next_id += n
        kind.extend([k] * n)
        open_ts.extend(list(np.broadcast_to(opened, (n,))))
        role.extend([r] * n)
        return ids

    b = _Builder()

    # ---------------- legit traffic ----------------
    cust_ids = np.arange(C)
    for d in range(D):
        alive = cust_open < (d + 1) * DAY
        # purchases
        n_buy = rng.poisson(activity * alive)
        buyers = np.repeat(cust_ids, n_buy)
        n = len(buyers)
        fav = rng.random(n) < 0.6
        m_local = np.where(fav, favourites[buyers, rng.integers(0, 5, n)], rng.choice(M, n, p=popularity))
        ts = d * DAY + _hours(rng, n)
        ok = (ts > cust_open[buyers]) & (ts > merch_open[m_local])
        amt = np.exp(rng.normal(merch_mu[m_local], 0.7))
        gift = rng.random(n) < 0.05
        amt = np.where(gift, rng.choice([25.0, 50.0, 100.0, 150.0, 200.0], n), amt)
        b.add(buyers[ok], merchant_ids[m_local][ok], ts[ok], amt[ok], 0,
              (rng.random(n) < 0.04)[ok].astype(np.int8), 0)

        # p2p transfers, mostly within community
        n_p2p = rng.poisson(p2p_activity * alive)
        senders = np.repeat(cust_ids, n_p2p)
        n = len(senders)
        same = rng.random(n) < 0.85
        recv = rng.integers(0, C, n)
        for i in np.where(same)[0]:
            members = np.flatnonzero(community == community[senders[i]])
            recv[i] = rng.choice(members)
        keep = (recv != senders) & alive[recv]
        ts = d * DAY + _hours(rng, n)
        keep &= (ts > cust_open[senders]) & (ts > cust_open[recv])
        big = rng.random(n) < 0.15  # rent, family support, splitting a trip
        amt = np.where(big, np.exp(rng.normal(5.8, 0.8, n)), np.exp(rng.normal(4.0, 1.0, n)))
        rnd = rng.random(n) < 0.4
        amt = np.where(rnd, np.maximum(10, np.round(amt, -1)), amt)
        b.add(senders[keep], recv[keep], ts[keep], amt[keep], 1,
              (rng.random(n) < 0.04)[keep].astype(np.int8), 0)

        # rent splits: one person pays 3-5 friends round amounts within an hour
        splitters = cust_ids[(rng.random(C) < cfg.rent_split_prob) & alive]
        for s in splitters:
            k = rng.integers(3, 6)
            friends = rng.choice(np.flatnonzero(community == community[s]), k)
            friends = friends[friends != s]
            if len(friends) == 0:
                continue
            t0 = d * DAY + _hours(rng, 1)[0]
            ts = t0 + np.sort(rng.uniform(0, HOUR, len(friends)))
            amt = np.full(len(friends), float(rng.choice([200, 250, 300, 400, 500])))
            b.add(s, friends, ts, amt, 1, 0, 0)

        # in-app purchases / top-ups: several small online charges in a few minutes
        bursty = cust_ids[(rng.random(C) < cfg.micro_burst_prob) & alive]
        for s in bursty:
            k = int(rng.integers(3, 9))
            t0 = d * DAY + _hours(rng, 1)[0]
            ts = t0 + np.sort(rng.uniform(0, 0.5 * HOUR, k))
            m = rng.choice(online[:max(3, len(online) // 10)], k)
            b.add(s, m, ts, rng.uniform(0.99, 9.99, k), 0, 0, 0)

    # legit hubs: collect P2P money from many people and move large sums onward
    hubs = cust_ids[(rng.random(C) < cfg.hub_frac) & (cust_open < 0)]
    hub_payee = rng.integers(0, C, len(hubs))
    for d in range(D):
        for h, payee in zip(hubs, hub_payee):
            k = rng.poisson(2.0)
            if k:
                payers = rng.choice(cust_ids[cust_open < d * DAY], k)
                amt = np.exp(rng.normal(5.5, 0.8, k))
                amt = np.where(rng.random(k) < 0.5, np.maximum(10, np.round(amt, -1)), amt)
                b.add(payers, h, d * DAY + _hours(rng, k), amt, 1, (rng.random(k) < 0.04).astype(np.int8), 0)
            if rng.random() < 0.5:
                to = rng.choice(exchanges) if rng.random() < 0.4 else payee
                b.add(h, to, d * DAY + rng.uniform(8, 22) * HOUR, np.exp(rng.normal(6.8, 0.6)),
                      0 if to >= C else 1, 0, 0)

    def victims(n, t):
        """Existing, active legit customers."""
        pool = cust_ids[(cust_open < t - 30 * DAY) & (activity > 0.3)]
        return rng.choice(pool, min(n, len(pool)), replace=False)

    def mule_open(n, start):
        """Recruited mules are old real accounts; the rest were opened for the job."""
        fresh = (start - rng.uniform(1, 30, n)) * DAY
        old = -rng.uniform(60, 2000, n) * DAY
        return np.where(rng.random(n) < cfg.recruited_mule_frac, old, fresh)

    def camouflage(acc, start_day, end_day, rate=0.8):
        """Ordinary traffic of fraudster-controlled accounts (labelled legit)."""
        for a in acc:
            for d in range(max(start_day, 0), min(end_day, D)):
                if rng.random() < 0.25:  # a friend pays them back for something
                    f = rng.choice(cust_ids[cust_open < d * DAY])
                    b.add(f, a, d * DAY + _hours(rng, 1), np.exp(rng.normal(4.0, 1.0, 1)), 1, 0, 0)
                k = rng.poisson(rate)
                if k == 0:
                    continue
                m = rng.choice(M, k, p=popularity)
                b.add(a, merchant_ids[m], d * DAY + _hours(rng, k),
                      np.exp(rng.normal(merch_mu[m], 0.7)), 0, 0, 0)

    # ---------------- pattern 1: mule rings ----------------
    for _ in range(cfg.n_rings):
        start = int(rng.integers(5, D - 12))
        length = int(rng.integers(10, 30))
        end = min(D, start + length)
        size = int(rng.integers(8, 20))  # spread thin so no single mule looks busy
        mules = new_accounts(size, "customer", mule_open(size, start), "mule")
        cashout = new_accounts(1, "customer", mule_open(1, start), "mule")[0]
        exchange = rng.choice(exchanges)
        camouflage(np.append(mules, cashout), start - 3, end + 3, rate=0.6)
        for d in range(start, end):
            for v in victims(rng.poisson(cfg.ring_victims_per_day), d * DAY):
                t0 = d * DAY + rng.uniform(0, 24) * HOUR
                k = int(rng.integers(1, 3))
                collectors = rng.choice(mules, k)
                ts = t0 + np.sort(rng.uniform(0, 2 * HOUR, k))
                amt = np.exp(rng.normal(5.6, 0.8, k))
                amt = np.where(rng.random(k) < 0.4, np.round(amt, -1), amt)  # "send 500 now"
                b.add(v, collectors, ts, amt, 1, (rng.random(k) < 0.6).astype(np.int8), 1)
                # layering: each collector forwards most of it to another member
                for c, tc, a in zip(collectors, ts, amt):
                    nxt = rng.choice(mules[mules != c]) if size > 1 else c
                    t1 = tc + rng.uniform(1, 12) * HOUR
                    a1 = a * rng.uniform(0.7, 0.95)
                    b.add(c, nxt, t1, a1, 1, 0, 1)
                    t2 = t1 + rng.uniform(1, 12) * HOUR
                    b.add(nxt, cashout, t2, a1 * rng.uniform(0.9, 0.99), 1, 0, 1)
            # cash-out sweeps the balance to an exchange once a day
            b.add(cashout, exchange, (d + 1) * DAY + rng.uniform(8, 20) * HOUR,
                  np.exp(rng.normal(7.5, 0.4)), 0, 0, 1)

    # ---------------- pattern 2: card testing ----------------
    for d in range(D):
        for v in victims(rng.poisson(cfg.card_tests_per_day), d * DAY):
            t0 = d * DAY + rng.uniform(0, 24) * HOUR
            k = int(rng.integers(4, 15))
            ts = t0 + np.sort(rng.uniform(0, 0.5 * HOUR, k))
            m = rng.choice(online, k)
            b.add(v, m, ts, rng.uniform(0.5, 9.99, k), 0, (rng.random(k) < 0.5).astype(np.int8), 2)
            j = int(rng.integers(1, 3))
            b.add(v, rng.choice(electronics, j), ts[-1] + np.sort(rng.uniform(0.2, 3, j)) * HOUR,
                  np.exp(rng.normal(6.0, 0.6, j)), 0, int(rng.random() < 0.5), 2)

    # ---------------- pattern 3: merchant collusion ----------------
    for _ in range(cfg.n_collusion_groups):
        start = int(rng.integers(5, D - 15))
        end = min(D, start + int(rng.integers(12, 30)))
        size = int(rng.integers(8, 20))
        members = new_accounts(size, "customer", mule_open(size, start - 10), "collusion")
        # shell merchants are sometimes registered long before they are used
        shop_open = -rng.uniform(100, 2000) if rng.random() < 0.5 else start - rng.uniform(1, 15)
        shop = new_accounts(1, "merchant", shop_open * DAY, "fake_merchant")[0]
        camouflage(members, start - 10, end + 5, rate=0.7)
        for d in range(start, end):
            for mbr in members:
                k = rng.poisson(0.4)
                if k:
                    amt = np.where(rng.random(k) < 0.3, rng.choice([100.0, 150.0, 200.0, 250.0], k),
                                   np.exp(rng.normal(4.8, 0.5, k)))
                    b.add(mbr, shop, d * DAY + _hours(rng, k), amt, 0, 0, 3)
            # a few honest customers also shop there
            k = rng.poisson(3.0)
            if k:
                buyers = rng.choice(cust_ids[cust_open < d * DAY], k)
                b.add(buyers, shop, d * DAY + _hours(rng, k), np.exp(rng.normal(3.6, 0.7, k)), 0, 0, 0)
            if rng.random() < 0.4:
                a, c = rng.choice(members, 2, replace=False)
                b.add(a, c, d * DAY + _hours(rng, 1), float(rng.choice([50, 100, 200])), 1, 0, 0)

    txns = b.frame()
    # a few generators can pick a counterparty that has not opened yet
    # (a late-joining friend, a merchant that opens next week); drop those
    opened = np.asarray(open_ts, dtype=float)
    ok = (txns["ts"] < D * DAY) & (txns["ts"] >= opened[txns["src"]]) & (txns["ts"] >= opened[txns["dst"]])
    txns = txns[ok].reset_index(drop=True)
    txns["txn_id"] = np.arange(len(txns))
    accounts = pd.DataFrame({
        "account_id": np.arange(next_id),
        "kind": kind,
        "open_ts": np.asarray(open_ts, dtype=float),
        "role": role,
    })
    accounts.attrs["config"] = asdict(cfg)
    return accounts, txns


if __name__ == "__main__":
    import time

    t = time.time()
    acc, tx = simulate()
    print(f"{len(acc)} accounts, {len(tx)} txns in {time.time() - t:.1f}s")
    print(tx["pattern"].map(PATTERN_NAMES).value_counts())
    print("fraud rate", tx["is_fraud"].mean().round(4))
