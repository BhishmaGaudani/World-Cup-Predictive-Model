"""
Out-of-sample accuracy check.

Trains the model only on matches before a cutoff date, then scores it on matches
it has never seen. Two holdouts:

  1. The 2022 World Cup    - train < 2022-11-01, predict all 64 games.
  2. 2023-2026 internationals - train < 2023-01-01, predict every competitive
     match since (a few thousand games, so the accuracy is statistically stable).

Everything is compared against three baselines so the numbers mean something:
  - random guessing            (1/3 each)
  - base rates                 (always predict the historical W/D/L frequency)
  - higher-Elo-wins            (naive accuracy reference, ignores draws)

Usage: python validate.py
"""

import warnings
from collections import deque

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import log_loss, accuracy_score
from scipy.stats import poisson as scipy_poisson

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

LN3 = np.log(3)   # log-loss of pure random guessing


# ---- Elo + form pass (identical logic to model.py) -------------------------
def k_factor(t):
    t = t.lower()
    if t == 'fifa world cup':
        return 60
    if any(s in t for s in ('uefa euro', 'copa américa', 'copa america',
                            'african cup of nations', 'afc asian cup',
                            'concacaf championship', 'gold cup',
                            'confederations cup', 'ofc nations cup')) and 'qualification' not in t:
        return 50
    if 'qualification' in t or 'nations league' in t:
        return 40
    if t == 'friendly':
        return 20
    return 30

def margin_mult(d):
    if d <= 1: return 1.0
    if d == 2: return 1.5
    if d == 3: return 1.75
    return 1.75 + (d - 3) / 8.0

def build_history(played):
    elo, form, last = {}, {}, {}
    rows = []
    for r in played.itertuples(index=False):
        ht, at, hs, as_ = r.home_team, r.away_team, r.home_score, r.away_score
        date, K, adv = r.date, k_factor(r.tournament), (0 if r.neutral else 1)
        eh, ea = elo.get(ht, 1500.0), elo.get(at, 1500.0)

        def fs(t):
            d = form.get(t)
            if not d:
                return 0.33, 1.30, 1.30
            n = len(d)
            return sum(x[0] for x in d)/n, sum(x[1] for x in d)/n, sum(x[2] for x in d)/n
        def rest(t):
            ld = last.get(t)
            return 30.0 if ld is None else float(np.clip((date-ld).days, 2, 60))

        hwr, hgf, hga = fs(ht); awr, agf, aga = fs(at)
        rows.append((date, r.tournament, hs, as_,
                     0 if hs > as_ else (1 if hs == as_ else 2),
                     eh, ea, eh-ea, adv, K, 1 if K == 60 else 0,
                     hwr, hgf, hga, awr, agf, aga,
                     hwr-awr, (hgf-hga)-(agf-aga), rest(ht), rest(at)))

        exp_h = 1.0/(1.0+10**(-((eh+100*adv)-ea)/400))
        res_h = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
        delta = K*margin_mult(abs(hs-as_))*(res_h-exp_h)
        elo[ht] = eh+delta; elo[at] = ea-delta
        form.setdefault(ht, deque(maxlen=10)).append((res_h, hs, as_))
        form.setdefault(at, deque(maxlen=10)).append((1.0-res_h if res_h != 0.5 else 0.5, as_, hs))
        last[ht] = date; last[at] = date

    cols = ['date', 'tournament', 'home_score', 'away_score', 'outcome',
            'elo_h', 'elo_a', 'elo_diff', 'home_adv', 'K', 'is_wc',
            'h_wr10', 'h_gf10', 'h_ga10', 'a_wr10', 'a_gf10', 'a_ga10',
            'd_wr10', 'd_gd10', 'h_rest', 'a_rest']
    return pd.DataFrame(rows, columns=cols)


FEATURES = ['elo_h', 'elo_a', 'elo_diff', 'home_adv', 'K', 'is_wc',
            'h_wr10', 'h_gf10', 'h_ga10', 'a_wr10', 'a_gf10', 'a_ga10',
            'd_wr10', 'd_gd10', 'h_rest', 'a_rest']
SUBJ = ['s_elo', 'o_elo', 's_elo_diff', 's_home', 'o_home', 'K', 'is_wc',
        's_wr10', 's_gf10', 's_ga10', 'o_wr10', 'o_gf10', 'o_ga10', 's_rest', 'o_rest']

def subject_rows(df):
    h = pd.DataFrame({'s_elo': df['elo_h'], 'o_elo': df['elo_a'], 's_elo_diff': df['elo_diff'],
                      's_home': df['home_adv'], 'o_home': 0, 'K': df['K'], 'is_wc': df['is_wc'],
                      's_wr10': df['h_wr10'], 's_gf10': df['h_gf10'], 's_ga10': df['h_ga10'],
                      'o_wr10': df['a_wr10'], 'o_gf10': df['a_gf10'], 'o_ga10': df['a_ga10'],
                      's_rest': df['h_rest'], 'o_rest': df['a_rest']})
    a = pd.DataFrame({'s_elo': df['elo_a'], 'o_elo': df['elo_h'], 's_elo_diff': -df['elo_diff'],
                      's_home': 0, 'o_home': df['home_adv'], 'K': df['K'], 'is_wc': df['is_wc'],
                      's_wr10': df['a_wr10'], 's_gf10': df['a_gf10'], 's_ga10': df['a_ga10'],
                      'o_wr10': df['h_wr10'], 'o_gf10': df['h_gf10'], 'o_ga10': df['h_ga10'],
                      's_rest': df['a_rest'], 'o_rest': df['h_rest']})
    return pd.concat([h, a], ignore_index=True)[SUBJ]

def poisson_probs(lh, la, n=12):
    gh = scipy_poisson.pmf(np.arange(n+1), lh)
    ga = scipy_poisson.pmf(np.arange(n+1), la)
    M = np.outer(gh, ga); M /= M.sum()
    return np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()

def fit_and_predict(train, test):
    """The shipped model: average of logistic regression + Poisson goal model."""
    w = 0.5 ** ((train['date'].max() - train['date']).dt.days / (365.25*12))
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, random_state=SEED))
    lr.fit(train[FEATURES], train['outcome'], logisticregression__sample_weight=w.values)
    pois = HistGradientBoostingRegressor(loss='poisson', max_iter=300, learning_rate=0.06,
                                         max_leaf_nodes=31, min_samples_leaf=50, random_state=SEED)
    ys = pd.concat([train['home_score'].clip(0, 10), train['away_score'].clip(0, 10)], ignore_index=True)
    pois.fit(subject_rows(train), ys, sample_weight=np.concatenate([w.values, w.values]))

    p_lr = lr.predict_proba(test[FEATURES])
    lam = np.clip(pois.predict(subject_rows(test)), 0.05, 6.0)
    n = len(test)
    p_po = np.array([poisson_probs(lh, la) for lh, la in zip(lam[:n], lam[n:])])
    return (p_lr + p_po) / 2.0

def report(name, test, probs, train):
    y = test['outcome'].values
    acc = accuracy_score(y, probs.argmax(axis=1))
    ll  = log_loss(y, probs, labels=[0, 1, 2])

    base = np.array([(train['outcome'] == k).mean() for k in (0, 1, 2)])
    ll_base = log_loss(y, np.tile(base, (len(y), 1)), labels=[0, 1, 2])
    # higher-Elo-wins accuracy reference (predict the favourite, never a draw)
    fav = np.where(test['elo_h'] + 100*test['home_adv'] >= test['elo_a'], 0, 2)
    acc_elo = accuracy_score(y, fav)

    print(f"\n  {name}  ({len(test)} matches, {test['date'].min().date()} to {test['date'].max().date()})")
    print(f"  {'-'*58}")
    print(f"  accuracy   model {acc:5.1%}   |  higher-Elo {acc_elo:5.1%}   random 33.3%")
    print(f"  log-loss   model {ll:.4f}  |  base-rate {ll_base:.4f}   random {LN3:.4f}")
    edge = (ll_base - ll) / (ll_base - 0.90) * 100  # rough % of the way to bookmaker-grade
    verdict = "beats" if ll < ll_base else "WORSE THAN"
    print(f"  -> model {verdict} the base-rate null model "
          f"({'good' if ll < ll_base else 'bad'})")
    return acc, ll, ll_base


def calibration(probs, y, bins=10):
    """Pool all class probabilities: when the model says p%, does it happen p%?"""
    P = probs.reshape(-1)
    hit = np.zeros_like(probs)
    for k in (0, 1, 2):
        hit[:, k] = (y == k)
    H = hit.reshape(-1)
    edges = np.linspace(0, 1, bins+1)
    print(f"\n  Calibration (2023-2026 test, all predicted probabilities pooled):")
    print(f"  {'predicted':>11} {'actual':>9} {'n':>7}")
    pred_pts, act_pts, n_pts = [], [], []
    for i in range(bins):
        m = (P >= edges[i]) & (P < edges[i+1])
        if m.sum() >= 30:
            print(f"  {P[m].mean():>10.1%} {H[m].mean():>9.1%} {m.sum():>7}")
            pred_pts.append(P[m].mean()); act_pts.append(H[m].mean()); n_pts.append(m.sum())
    return np.array(pred_pts), np.array(act_pts), np.array(n_pts)


def save_calibration_chart(pred, act, n, acc, ll, ll_base, n_test, path):
    BG, PANEL = '#1A1A2E', '#16213E'
    fig, ax = plt.subplots(figsize=(9, 8))
    fig.patch.set_facecolor(BG); ax.set_facecolor(PANEL)
    ax.plot([0, 1], [0, 1], '--', color='#888', linewidth=1.4, label='perfect calibration')
    ax.scatter(pred, act, s=np.clip(n/4, 30, 600), color='#3498DB',
               edgecolor='white', linewidth=0.6, alpha=0.9, zorder=5,
               label='model (bubble size = sample)')
    ax.plot(pred, act, color='#3498DB', linewidth=1.2, alpha=0.5, zorder=4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel('Predicted probability', fontsize=11, color='white')
    ax.set_ylabel('Actual frequency', fontsize=11, color='white')
    ax.set_title('Out-of-sample calibration\n'
                 f'{n_test:,} unseen competitive matches, 2023-2026',
                 fontsize=13, fontweight='bold', color='white', pad=12)
    txt = (f"accuracy   {acc:.1%}\n"
           f"log-loss   {ll:.3f}\n"
           f"base-rate  {ll_base:.3f}\n"
           f"random     {LN3:.3f}")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va='top', ha='left',
            fontsize=10, color='#DDD', family='monospace',
            bbox=dict(boxstyle='round', facecolor=BG, edgecolor='#444'))
    ax.legend(fontsize=9, facecolor=BG, labelcolor='white', loc='lower right')
    ax.tick_params(colors='white')
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('bottom', 'left'): ax.spines[sp].set_color('#444')
    ax.grid(alpha=0.12)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()


# ---- run --------------------------------------------------------------------
print("Out-of-sample validation")
print("=" * 62)

raw = pd.read_csv('data/raw/international_results.csv')
raw['date'] = pd.to_datetime(raw['date'])
raw['home_team'] = raw['home_team'].replace({'Curaçao': 'Curacao'})
raw['away_team'] = raw['away_team'].replace({'Curaçao': 'Curacao'})
raw = raw.sort_values('date').reset_index(drop=True)
played = raw[raw['home_score'].notna()].copy()
played['home_score'] = played['home_score'].astype(int)
played['away_score'] = played['away_score'].astype(int)

print(f"\nBuilding Elo/form history from {len(played):,} matches...")
hist = build_history(played)

# Test 1: 2022 World Cup, completely unseen
cut22 = pd.Timestamp('2022-11-01')
train1 = hist[hist['date'] < cut22]
test1  = hist[(hist['date'] >= cut22) & (hist['date'] <= '2022-12-31') &
              (hist['tournament'] == 'FIFA World Cup')]
probs1 = fit_and_predict(train1, test1)
report("TEST 1 - 2022 World Cup (unseen)", test1, probs1, train1)

# Test 2: all competitive internationals 2023-2026, unseen
cut23 = pd.Timestamp('2023-01-01')
train2 = hist[hist['date'] < cut23]
test2  = hist[(hist['date'] >= cut23) & (hist['tournament'] != 'Friendly')].copy()
probs2 = fit_and_predict(train2, test2)
acc2, ll2, llb2 = report("TEST 2 - 2023-2026 competitive matches (unseen)", test2, probs2, train2)

pred_pts, act_pts, n_pts = calibration(probs2, test2['outcome'].values)

os.makedirs('outputs', exist_ok=True)
save_calibration_chart(pred_pts, act_pts, n_pts, acc2, ll2, llb2, len(test2),
                       'outputs/wc2026_calibration.png')
print("\n  saved outputs/wc2026_calibration.png")

print("\n" + "=" * 62)
print("Reference points:  random log-loss 1.099  |  bookmakers ~0.95")
print("A model is useful if it beats the base-rate null on log-loss and")
print("clears ~50% three-way accuracy (draws are near-unpredictable).")
