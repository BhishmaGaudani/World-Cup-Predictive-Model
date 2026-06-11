"""
FIFA World Cup 2026 prediction model.

Builds Elo ratings and rolling form from ~49k international results (1872-2026),
trains win/draw/loss models with walk-forward validation on the 2006-2022 World
Cups, then estimates 2026 outcome probabilities with a 50,000-run Monte Carlo
simulation of the official tournament bracket.

Usage:   python model.py          (expects CSVs in data/raw/)
Output:  data/processed/*.csv, outputs/*.png
"""

import os, random, warnings, itertools, time
from collections import deque

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, accuracy_score
from scipy.stats import poisson as scipy_poisson

warnings.filterwarnings('ignore')
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE = os.path.dirname(os.path.abspath(__file__))
RAW  = os.path.join(BASE, 'data', 'raw')
OUT  = os.path.join(BASE, 'data', 'processed')
FIGS = os.path.join(BASE, 'outputs')
for d in (OUT, FIGS):
    os.makedirs(d, exist_ok=True)

TOURNAMENT_START = pd.Timestamp('2026-06-11')
N_SIMS = 50_000


# ----------------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------------
print("FIFA World Cup 2026 prediction model")
print("=" * 60)
print("\n[1/8] Loading data")

results = pd.read_csv(os.path.join(RAW, 'international_results.csv'))
results['date'] = pd.to_datetime(results['date'])
# align spelling with the project files (only mismatch across the 48 teams)
results['home_team'] = results['home_team'].replace({'Curaçao': 'Curacao'})
results['away_team'] = results['away_team'].replace({'Curaçao': 'Curacao'})
results = results.sort_values('date').reset_index(drop=True)

played = results[results['home_score'].notna()].copy()
played['home_score'] = played['home_score'].astype(int)
played['away_score'] = played['away_score'].astype(int)

groups_26 = pd.read_csv(os.path.join(RAW, 'wc2026_groups.csv'))
rankings  = pd.read_csv(os.path.join(RAW, 'fifa_rankings_2026.csv'))
team_feat = pd.read_csv(os.path.join(RAW, 'team_features.csv'))   # confederation, market odds
squad_val = pd.read_csv(os.path.join(RAW, 'squad_market_values.csv'))

team_list  = groups_26['team'].tolist()
TEAM_GROUP = dict(zip(groups_26['team'], groups_26['group']))
HOSTS      = {'United States', 'Canada', 'Mexico'}

# the dataset ships the 2026 group fixtures as unplayed rows, with real venues
fixtures_26 = results[(results['home_score'].isna()) &
                      (results['tournament'] == 'FIFA World Cup') &
                      (results['date'] >= TOURNAMENT_START)]
GROUP_FIXTURES = [(r['home_team'], r['away_team'], 0 if r['neutral'] else 1)
                  for _, r in fixtures_26.iterrows()]
assert len(GROUP_FIXTURES) == 72, f"expected 72 group fixtures, got {len(GROUP_FIXTURES)}"

print(f"  {len(played):,} played internationals "
      f"({played['date'].min().date()} to {played['date'].max().date()})")
print(f"  {len(GROUP_FIXTURES)} scheduled 2026 group fixtures")


# ----------------------------------------------------------------------------
# 2. Elo ratings and rolling form (one chronological pass, no leakage)
# ----------------------------------------------------------------------------
print("\n[2/8] Computing Elo ratings and rolling form")

def k_factor(tournament):
    """K by match importance, following the eloratings.net convention."""
    t = tournament.lower()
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

def margin_mult(diff):
    """Goal-margin multiplier on K (eloratings.net)."""
    if diff <= 1: return 1.0
    if diff == 2: return 1.5
    if diff == 3: return 1.75
    return 1.75 + (diff - 3) / 8.0

HOME_ELO_BONUS = 100
elo       = {}   # team -> rating
form      = {}   # team -> deque of (points, gf, ga), last 10 matches
last_date = {}   # team -> date of most recent match

def get_elo(t):
    return elo.get(t, 1500.0)

def form_stats(t):
    """(win rate, goals for/game, goals against/game) over last <=10 matches."""
    d = form.get(t)
    if not d:
        return 0.33, 1.30, 1.30   # neutral prior for debutants
    n = len(d)
    return (sum(x[0] for x in d) / n,
            sum(x[1] for x in d) / n,
            sum(x[2] for x in d) / n)

def rest_days(t, date):
    ld = last_date.get(t)
    if ld is None:
        return 30.0
    return float(np.clip((date - ld).days, 2, 60))

snap_rows  = []                           # feature snapshots taken before each update
TRAIN_FROM = pd.Timestamp('1972-01-01')   # a century of Elo warm-up before this

for row in played.itertuples(index=False):
    ht, at, hs, as_ = row.home_team, row.away_team, row.home_score, row.away_score
    date, K = row.date, k_factor(row.tournament)
    home_adv = 0 if row.neutral else 1
    eh, ea = get_elo(ht), get_elo(at)

    if date >= TRAIN_FROM:
        h_wr, h_gf, h_ga = form_stats(ht)
        a_wr, a_gf, a_ga = form_stats(at)
        snap_rows.append((
            date, ht, at, hs, as_,
            0 if hs > as_ else (1 if hs == as_ else 2),
            eh, ea, eh - ea, home_adv, K, 1 if K == 60 else 0,
            h_wr, h_gf, h_ga, a_wr, a_gf, a_ga,
            h_wr - a_wr, (h_gf - h_ga) - (a_gf - a_ga),
            rest_days(ht, date), rest_days(at, date),
        ))

    # rating update
    exp_h = 1.0 / (1.0 + 10 ** (-((eh + HOME_ELO_BONUS * home_adv) - ea) / 400))
    res_h = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
    delta = K * margin_mult(abs(hs - as_)) * (res_h - exp_h)
    elo[ht] = eh + delta
    elo[at] = ea - delta

    # form / rest update
    form.setdefault(ht, deque(maxlen=10)).append((res_h, hs, as_))
    form.setdefault(at, deque(maxlen=10)).append((1.0 - res_h if res_h != 0.5 else 0.5, as_, hs))
    last_date[ht] = date
    last_date[at] = date

FEATURES = ['elo_h', 'elo_a', 'elo_diff', 'home_adv', 'K', 'is_wc',
            'h_wr10', 'h_gf10', 'h_ga10', 'a_wr10', 'a_gf10', 'a_ga10',
            'd_wr10', 'd_gd10', 'h_rest', 'a_rest']
hist = pd.DataFrame(snap_rows, columns=(
    ['date', 'home_team', 'away_team', 'home_score', 'away_score', 'outcome'] + FEATURES))

print(f"  {len(hist):,} training matches since {TRAIN_FROM.year}, {len(FEATURES)} features")
print("  current Elo top 5: " + ", ".join(
    f"{t} {v:.0f}" for t, v in sorted(elo.items(), key=lambda x: -x[1])[:5]))


# ----------------------------------------------------------------------------
# 3. Models
# ----------------------------------------------------------------------------
DECAY_HALF_LIFE_DAYS = 365.25 * 12   # recent matches count more

def decay_weights(dates, cutoff):
    return 0.5 ** ((cutoff - dates).dt.days / DECAY_HALF_LIFE_DAYS)

# the Poisson goal model sees two mirrored rows per match ("subject" attacks)
SUBJ_FEATURES = ['s_elo', 'o_elo', 's_elo_diff', 's_home', 'o_home', 'K', 'is_wc',
                 's_wr10', 's_gf10', 's_ga10', 'o_wr10', 'o_gf10', 'o_ga10',
                 's_rest', 'o_rest']

def make_subject_rows(df):
    h = pd.DataFrame({
        's_elo': df['elo_h'], 'o_elo': df['elo_a'], 's_elo_diff': df['elo_diff'],
        's_home': df['home_adv'], 'o_home': 0, 'K': df['K'], 'is_wc': df['is_wc'],
        's_wr10': df['h_wr10'], 's_gf10': df['h_gf10'], 's_ga10': df['h_ga10'],
        'o_wr10': df['a_wr10'], 'o_gf10': df['a_gf10'], 'o_ga10': df['a_ga10'],
        's_rest': df['h_rest'], 'o_rest': df['a_rest'],
    })
    a = pd.DataFrame({
        's_elo': df['elo_a'], 'o_elo': df['elo_h'], 's_elo_diff': -df['elo_diff'],
        's_home': 0, 'o_home': df['home_adv'], 'K': df['K'], 'is_wc': df['is_wc'],
        's_wr10': df['a_wr10'], 's_gf10': df['a_gf10'], 's_ga10': df['a_ga10'],
        'o_wr10': df['h_wr10'], 'o_gf10': df['h_gf10'], 'o_ga10': df['h_ga10'],
        's_rest': df['a_rest'], 'o_rest': df['h_rest'],
    })
    X = pd.concat([h, a], ignore_index=True)[SUBJ_FEATURES]
    y = pd.concat([df['home_score'].clip(0, 10), df['away_score'].clip(0, 10)],
                  ignore_index=True)
    return X, y

MAX_GOALS = 12

def poisson_outcome_probs(lam_h, lam_a):
    """Win/draw/loss probabilities from an independent-Poisson score matrix."""
    gh = scipy_poisson.pmf(np.arange(MAX_GOALS + 1), lam_h)
    ga = scipy_poisson.pmf(np.arange(MAX_GOALS + 1), lam_a)
    M = np.outer(gh, ga)
    M /= M.sum()
    return np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()

def fit_models(train_df, cutoff):
    w = decay_weights(train_df['date'], cutoff).values
    X, y = train_df[FEATURES], train_df['outcome']

    elo_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
    elo_lr.fit(X[['elo_diff', 'home_adv']], y, logisticregression__sample_weight=w)

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, random_state=SEED))
    lr.fit(X, y, logisticregression__sample_weight=w)

    xgb = XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
        reg_lambda=2.0, eval_metric='mlogloss', random_state=SEED, verbosity=0)
    xgb.fit(X, y, sample_weight=w)

    Xs, ys = make_subject_rows(train_df)
    pois = HistGradientBoostingRegressor(
        loss='poisson', max_iter=300, learning_rate=0.06,
        max_leaf_nodes=31, min_samples_leaf=50, random_state=SEED)
    pois.fit(Xs, ys, sample_weight=np.concatenate([w, w]))

    return {'elo_lr': elo_lr, 'lr': lr, 'xgb': xgb, 'pois': pois}

def predict_all(models, df):
    """Outcome probabilities (n, 3) per model, plus Poisson goal expectations."""
    X = df[FEATURES]
    out = {
        'elo_lr': models['elo_lr'].predict_proba(X[['elo_diff', 'home_adv']]),
        'lr':     models['lr'].predict_proba(X),
        'xgb':    models['xgb'].predict_proba(X),
    }
    Xs, _ = make_subject_rows(df)
    lam = np.clip(models['pois'].predict(Xs), 0.05, 6.0)
    n = len(df)
    lam_h, lam_a = lam[:n], lam[n:]
    out['pois'] = np.array([poisson_outcome_probs(lh, la) for lh, la in zip(lam_h, lam_a)])
    out['ens']  = (out['lr'] + out['xgb'] + out['pois']) / 3.0
    out['_lams'] = (lam_h, lam_a)
    return out


# ----------------------------------------------------------------------------
# 4. Walk-forward validation: train strictly before each World Cup, test on it
# ----------------------------------------------------------------------------
print("\n[3/8] Walk-forward validation on the 2006-2022 World Cups")

VAL_WCS = [2006, 2010, 2014, 2018, 2022]
MODEL_NAMES = ['elo_lr', 'lr', 'xgb', 'pois', 'ens']
LABELS = {'elo_lr': 'Elo-only LR (baseline)', 'lr': 'Logistic Regression',
          'xgb': 'XGBoost', 'pois': 'Poisson (goals)', 'ens': 'Ensemble (LR+XGB+Poisson)'}

ll_table  = {m: {} for m in MODEL_NAMES}
acc_table = {m: {} for m in MODEL_NAMES}
oof_model = {m: [] for m in MODEL_NAMES}
oof_y, oof_fold = [], []

t0 = time.time()
for wc_year in VAL_WCS:
    is_wc_match = (hist['is_wc'] == 1) & (hist['date'].dt.year == wc_year)
    test = hist[is_wc_match]
    cutoff = test['date'].min()
    train = hist[hist['date'] < cutoff]

    models = fit_models(train, cutoff)
    preds  = predict_all(models, test)

    for m in MODEL_NAMES:
        ll_table[m][wc_year]  = log_loss(test['outcome'], preds[m], labels=[0, 1, 2])
        acc_table[m][wc_year] = accuracy_score(test['outcome'], preds[m].argmax(axis=1))
        oof_model[m].append(preds[m])

    oof_y.append(test['outcome'].values)
    oof_fold.append(np.full(len(test), wc_year))

oof_model = {m: np.vstack(v) for m, v in oof_model.items()}
oof_y = np.concatenate(oof_y)
oof_fold = np.concatenate(oof_fold)

# pick the best single model or simple average by pooled out-of-fold log-loss
CANDIDATE_COMBOS = [('lr',), ('xgb',), ('pois',),
                    ('lr', 'pois'), ('lr', 'xgb'), ('xgb', 'pois'),
                    ('lr', 'xgb', 'pois')]
combo_ll = {c: log_loss(oof_y, np.mean([oof_model[m] for m in c], axis=0), labels=[0, 1, 2])
            for c in CANDIDATE_COMBOS}
BEST_COMBO = min(combo_ll, key=combo_ll.get)
oof_probs = np.mean([oof_model[m] for m in BEST_COMBO], axis=0)

# isotonic calibration, kept only if it helps in leave-one-fold-out evaluation
def calibrate_probs(fit_p, fit_y, apply_p):
    out = np.zeros_like(apply_p)
    for c in range(3):
        iso = IsotonicRegression(out_of_bounds='clip', y_min=1e-4, y_max=1 - 1e-4)
        iso.fit(fit_p[:, c], (fit_y == c).astype(float))
        out[:, c] = iso.predict(apply_p[:, c])
    return out / out.sum(axis=1, keepdims=True)

cal_probs = np.zeros_like(oof_probs)
for wc_year in VAL_WCS:
    m = oof_fold == wc_year
    cal_probs[m] = calibrate_probs(oof_probs[~m], oof_y[~m], oof_probs[m])

ens_ll_pooled = log_loss(oof_y, oof_probs, labels=[0, 1, 2])
cal_ll_pooled = log_loss(oof_y, cal_probs, labels=[0, 1, 2])
USE_CALIBRATION = cal_ll_pooled < ens_ll_pooled - 0.005

print("\n  Log-loss by World Cup (lower is better):")
print(f"  {'model':<28}" + "".join(f"{y:>9}" for y in VAL_WCS) + f"{'mean':>9}")
for m in MODEL_NAMES:
    vals = [ll_table[m][y] for y in VAL_WCS]
    print(f"  {LABELS[m]:<28}" + "".join(f"{v:>9.4f}" for v in vals) + f"{np.mean(vals):>9.4f}")

mean_acc = {m: np.mean([acc_table[m][y] for y in VAL_WCS]) for m in MODEL_NAMES}
print("\n  mean accuracy: " + ", ".join(
    f"{LABELS[m].split(' (')[0]} {mean_acc[m]:.1%}" for m in MODEL_NAMES))

print("\n  Model selection (pooled out-of-fold log-loss):")
for c in sorted(combo_ll, key=combo_ll.get):
    marker = "  <- selected" if c == BEST_COMBO else ""
    print(f"    {' + '.join(c):<22}{combo_ll[c]:.4f}{marker}")

print(f"\n  isotonic calibration: {ens_ll_pooled:.4f} -> {cal_ll_pooled:.4f} "
      f"({'kept' if USE_CALIBRATION else 'rejected, no gain'})")
print(f"  validation time: {time.time() - t0:.0f}s")

final_calibrator = (lambda p: calibrate_probs(oof_probs, oof_y, p)) if USE_CALIBRATION else (lambda p: p)


# ----------------------------------------------------------------------------
# 5. Final fit and the 2026 team table
# ----------------------------------------------------------------------------
print("\n[4/8] Final fit and 2026 team strength table")

final_models = fit_models(hist[hist['date'] < TOURNAMENT_START], TOURNAMENT_START)

strength = pd.DataFrame({'team': team_list})
strength['group']   = strength['team'].map(TEAM_GROUP)
strength['is_host'] = strength['team'].isin(HOSTS).astype(int)
strength['elo']     = strength['team'].map(get_elo)
strength[['form_wr10', 'form_gf10', 'form_ga10']] = [form_stats(t) for t in strength['team']]

strength = strength.merge(rankings[['team', 'fifa_rank', 'fifa_points']], on='team', how='left')
strength = strength.merge(team_feat[['team', 'confederation', 'win_prob_pct']], on='team', how='left')
strength = strength.merge(squad_val[['team', 'squad_value_mEUR', 'log_squad_value']], on='team', how='left')

# shrink Elo slightly toward a squad-market-value regression: squad value carries
# forward-looking quality information that past results don't capture yet
mv = strength.dropna(subset=['log_squad_value'])
b, a = np.polyfit(mv['log_squad_value'], mv['elo'], 1)
strength['elo_value_implied'] = (a + b * strength['log_squad_value']).fillna(strength['elo'])
MV_WEIGHT = 0.15
strength['elo_adj'] = (1 - MV_WEIGHT) * strength['elo'] + MV_WEIGHT * strength['elo_value_implied']

strength.to_csv(os.path.join(OUT, 'team_strength_2026.csv'), index=False)

print(f"  market-value regression: elo ~ {a:.0f} + {b:.1f} * log(value), weight {MV_WEIGHT:.0%}")
print("\n  top 10 by adjusted Elo:")
for _, r in strength.nlargest(10, 'elo_adj').iterrows():
    host = " (host)" if r['is_host'] else ""
    print(f"    {r['team']:<22} {r['elo']:.0f} -> {r['elo_adj']:.0f}   "
          f"FIFA #{int(r['fifa_rank'])}, form {r['form_wr10']:.0%} WR{host}")


# ----------------------------------------------------------------------------
# 6. Match probability cache (every ordered pair, neutral and home-venue)
# ----------------------------------------------------------------------------
print("\n[5/8] Precomputing match probabilities")

_S = strength.set_index('team')
REST_TOURN = 5.0   # typical days between tournament matches

def matchup_row(home, away, home_adv):
    h, a = _S.loc[home], _S.loc[away]
    return {
        'elo_h': h['elo_adj'], 'elo_a': a['elo_adj'], 'elo_diff': h['elo_adj'] - a['elo_adj'],
        'home_adv': home_adv, 'K': 60, 'is_wc': 1,
        'h_wr10': h['form_wr10'], 'h_gf10': h['form_gf10'], 'h_ga10': h['form_ga10'],
        'a_wr10': a['form_wr10'], 'a_gf10': a['form_gf10'], 'a_ga10': a['form_ga10'],
        'd_wr10': h['form_wr10'] - a['form_wr10'],
        'd_gd10': (h['form_gf10'] - h['form_ga10']) - (a['form_gf10'] - a['form_ga10']),
        'h_rest': REST_TOURN, 'a_rest': REST_TOURN,
        'home_score': 0, 'away_score': 0,   # dummies for make_subject_rows
    }

pairs, rows = [], []
for h_team, a_team in itertools.permutations(team_list, 2):
    for adv in (0, 1):
        pairs.append((h_team, a_team, adv))
        rows.append(matchup_row(h_team, a_team, adv))

cache_df = pd.DataFrame(rows)
preds = predict_all(final_models, cache_df)
ens_probs = final_calibrator(np.mean([preds[m] for m in BEST_COMBO], axis=0))
lam_h, lam_a = preds['_lams']

CACHE = {}
for (h_team, a_team, adv), p, lh, la in zip(pairs, ens_probs, lam_h, lam_a):
    CACHE[(h_team, a_team, adv)] = (float(p[0]), float(p[1]), float(p[2]), float(lh), float(la))

print(f"  {len(CACHE):,} matchups cached")


# ----------------------------------------------------------------------------
# 7. Monte Carlo simulation of the real tournament
# ----------------------------------------------------------------------------
print(f"\n[6/8] Simulating the tournament {N_SIMS:,} times")

# Round-of-32 template from the published FIFA schedule (matches 73-88).
# W = group winner, R = runner-up, T = third place (allowed groups listed).
R32_TEMPLATE = {
    73: ('R', 'A', 'R', 'B'), 74: ('W', 'E', 'T', 'ABCDF'),
    75: ('W', 'F', 'R', 'C'), 76: ('W', 'C', 'R', 'F'),
    77: ('W', 'I', 'T', 'CDFGH'), 78: ('R', 'E', 'R', 'I'),
    79: ('W', 'A', 'T', 'CEFHI'), 80: ('W', 'L', 'T', 'EHIJK'),
    81: ('W', 'D', 'T', 'BEFIJ'), 82: ('W', 'G', 'T', 'AEHIJ'),
    83: ('R', 'K', 'R', 'L'), 84: ('W', 'H', 'R', 'J'),
    85: ('W', 'B', 'T', 'EFGIJ'), 86: ('W', 'J', 'R', 'H'),
    87: ('W', 'K', 'T', 'DEIJL'), 88: ('R', 'D', 'R', 'G'),
}
R16_TREE = {89: (74, 77), 90: (73, 75), 91: (76, 78), 92: (79, 80),
            93: (83, 84), 94: (81, 82), 95: (86, 88), 96: (85, 87)}
QF_TREE  = {97: (89, 90), 98: (93, 94), 99: (91, 92), 100: (95, 96)}
SF_TREE  = {101: (97, 98), 102: (99, 100)}

THIRD_SLOTS = sorted([(m, set(spec[3])) for m, spec in R32_TEMPLATE.items() if spec[2] == 'T'],
                     key=lambda x: len(x[1]))

def assign_thirds(qualified_groups):
    """Backtracking assignment of third-place slots to qualified groups."""
    assignment, used = {}, set()
    def bt(i):
        if i == len(THIRD_SLOTS):
            return True
        m, allowed = THIRD_SLOTS[i]
        for g in qualified_groups:
            if g not in used and g in allowed:
                assignment[m] = g
                used.add(g)
                if bt(i + 1):
                    return True
                del assignment[m]
                used.discard(g)
        return False
    if not bt(0):   # fall back to a free assignment if the constraints can't be met
        assignment.clear()
        used.clear()
        for m, _ in THIRD_SLOTS:
            g = next(g for g in qualified_groups if g not in used)
            assignment[m] = g
            used.add(g)
    return assignment

def ko_home_adv(t1, t2, rnd):
    """Mexico and Canada host knockout games only through the round of 16;
    every match from the quarterfinals on is played in the United States."""
    def at_home(t):
        if t == 'United States':
            return True
        if t in ('Mexico', 'Canada'):
            return rnd in ('r32', 'r16')
        return False
    h1, h2 = at_home(t1), at_home(t2)
    if h1 and not h2: return 1, t1, t2
    if h2 and not h1: return 1, t2, t1
    return 0, t1, t2

def sim_group_match(home, away, adv):
    """Points from the classifier, goals from the Poisson rates (tiebreakers)."""
    ph, pdr, pa, lh, la = CACHE[(home, away, adv)]
    r = random.random()
    hg = np.random.poisson(lh)
    ag = np.random.poisson(la)
    if r < ph:
        if hg <= ag: hg = ag + 1
        return 3, 0, hg, ag
    elif r < ph + pdr:
        hg = ag = min(hg, ag)
        return 1, 1, hg, ag
    else:
        if ag <= hg: ag = hg + 1
        return 0, 3, hg, ag

def sim_ko_match(t1, t2, rnd):
    """No draws: the draw probability splits evenly (extra time / penalties)."""
    adv, home, away = ko_home_adv(t1, t2, rnd)
    ph, pdr, pa, _, _ = CACHE[(home, away, adv)]
    return home if random.random() < ph + pdr * 0.5 else away

GROUP_TEAMS = groups_26.groupby('group')['team'].apply(list).to_dict()
ROUND_KEYS  = ['r32', 'r16', 'qf', 'sf', 'final', 'champion']
counters    = {k: {t: 0 for t in team_list} for k in ROUND_KEYS}
group_win_counter = {t: 0 for t in team_list}

t0 = time.time()
for _ in range(N_SIMS):
    # group stage: the 72 real fixtures
    table = {t: [0, 0, 0, random.random()] for t in team_list}   # pts, gd, gf, tiebreak jitter
    for home, away, adv in GROUP_FIXTURES:
        hp, ap, hg, ag = sim_group_match(home, away, adv)
        th, ta = table[home], table[away]
        th[0] += hp; th[1] += hg - ag; th[2] += hg
        ta[0] += ap; ta[1] += ag - hg; ta[2] += ag

    winners, runners, thirds = {}, {}, []
    for g, teams in GROUP_TEAMS.items():
        order = sorted(teams, key=lambda t: tuple(table[t]), reverse=True)
        winners[g], runners[g] = order[0], order[1]
        group_win_counter[order[0]] += 1
        thirds.append((tuple(table[order[2]]), g, order[2]))

    thirds.sort(reverse=True)
    qualified_thirds = {g: t for _, g, t in thirds[:8]}
    slot_map = assign_thirds(set(qualified_thirds.keys()))

    # knockout rounds
    ko = {}
    for m, (k1, g1, k2, g2) in R32_TEMPLATE.items():
        t1 = winners[g1] if k1 == 'W' else runners[g1]
        t2 = runners[g2] if k2 == 'R' else qualified_thirds[slot_map[m]]
        ko[m] = (t1, t2)

    for m, (t1, t2) in ko.items():
        counters['r32'][t1] += 1; counters['r32'][t2] += 1
        ko[m] = sim_ko_match(t1, t2, 'r32')

    for tree, key in ((R16_TREE, 'r16'), (QF_TREE, 'qf'), (SF_TREE, 'sf')):
        nxt = {}
        for m, (m1, m2) in tree.items():
            t1, t2 = ko[m1], ko[m2]
            counters[key][t1] += 1; counters[key][t2] += 1
            nxt[m] = sim_ko_match(t1, t2, key)
        ko = nxt

    f1, f2 = ko[101], ko[102]
    counters['final'][f1] += 1; counters['final'][f2] += 1
    counters['champion'][sim_ko_match(f1, f2, 'final')] += 1

print(f"  done in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------
# 8. Results and charts
# ----------------------------------------------------------------------------
print("\n[7/8] Results")

res = pd.DataFrame({'team': team_list})
res['group'] = res['team'].map(TEAM_GROUP)
for k in ROUND_KEYS:
    res[f'{k}_prob'] = res['team'].map(lambda t: counters[k][t] / N_SIMS * 100)
res['group_win_prob'] = res['team'].map(lambda t: group_win_counter[t] / N_SIMS * 100)
res = (res.merge(strength[['team', 'fifa_rank', 'confederation', 'elo', 'elo_adj', 'win_prob_pct']],
                 on='team', how='left')
          .sort_values('champion_prob', ascending=False).reset_index(drop=True))
res.index += 1
res.to_csv(os.path.join(OUT, 'wc2026_predictions.csv'), index=True, index_label='model_rank')

print(f"\n  {'rank':>4} {'team':<23}{'grp':<5}{'elo':>5}{'champ%':>8}{'final%':>8}"
      f"{'semi%':>8}{'qf%':>8}  market")
for idx, r in res.head(20).iterrows():
    mkt = f"{r['win_prob_pct']:.1f}%" if pd.notna(r['win_prob_pct']) and r['win_prob_pct'] > 0 else "-"
    print(f"  {idx:>4} {r['team']:<23}{r['group']:<5}{r['elo_adj']:>5.0f}{r['champion_prob']:>8.2f}"
          f"{r['final_prob']:>8.2f}{r['sf_prob']:>8.2f}{r['qf_prob']:>8.2f}  {mkt}")

print("\n[8/8] Charts")
CONF_COLORS = {'UEFA': '#3498DB', 'CONMEBOL': '#2ECC71', 'CONCACAF': '#F39C12',
               'AFC': '#E74C3C', 'CAF': '#9B59B6', 'OFC': '#1ABC9C'}
BG, PANEL = '#1A1A2E', '#16213E'

# win probability + market comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))
fig.patch.set_facecolor(BG)
for ax in (ax1, ax2):
    ax.set_facecolor(PANEL)

top20 = res.head(20)
colors = [CONF_COLORS.get(str(c), '#95A5A6') for c in top20['confederation']]
bars = ax1.barh(range(len(top20)), top20['champion_prob'], color=colors, edgecolor=BG, linewidth=0.6)
ax1.set_yticks(range(len(top20)))
ax1.set_yticklabels(top20['team'], fontsize=10, color='white')
ax1.invert_yaxis()
ax1.set_xlabel('Championship probability (%)', fontsize=11, color='white')
ax1.set_title(f'2026 World Cup win probability, top 20\n({N_SIMS:,} simulations of the official bracket)',
              fontsize=12, fontweight='bold', color='white', pad=10)
ax1.axvline(100 / 48, color='#888', linestyle='--', alpha=0.55, label=f'random baseline ({100/48:.1f}%)')
ax1.legend(fontsize=9, facecolor=BG, labelcolor='white', loc='lower right')
ax1.tick_params(colors='white')
for sp in ('top', 'right'): ax1.spines[sp].set_visible(False)
for sp in ('bottom', 'left'): ax1.spines[sp].set_color('#444')
for i, (bar, p) in enumerate(zip(bars, top20['champion_prob'])):
    ax1.text(bar.get_width() + 0.05, i, f'{p:.1f}%', va='center', fontsize=9, color='#DDD')

mkt = res[res['win_prob_pct'].notna() & (res['win_prob_pct'] > 0)].head(12)
x = np.arange(len(mkt))
w = 0.38
ax2.bar(x - w/2, mkt['champion_prob'], w, label=f"model ({' + '.join(BEST_COMBO)})", color='#3498DB', alpha=0.9)
ax2.bar(x + w/2, mkt['win_prob_pct'],  w, label='betting market', color='#F39C12', alpha=0.9)
ax2.set_xticks(x)
ax2.set_xticklabels(mkt['team'], rotation=38, ha='right', fontsize=9, color='white')
ax2.set_ylabel('Win probability (%)', fontsize=11, color='white')
ax2.set_title('Model vs. betting market, top contenders', fontsize=12, fontweight='bold', color='white', pad=10)
ax2.legend(fontsize=9, facecolor=BG, labelcolor='white')
ax2.tick_params(colors='white')
for sp in ('top', 'right'): ax2.spines[sp].set_visible(False)
for sp in ('bottom', 'left'): ax2.spines[sp].set_color('#444')

conf_patches = [mpatches.Patch(color=c, label=k) for k, c in CONF_COLORS.items()]
fig.legend(handles=conf_patches, loc='lower center', ncol=6, fontsize=9, facecolor=BG,
           labelcolor='white', title='Confederation', title_fontsize=9, bbox_to_anchor=(0.5, -0.02))
fig.suptitle('FIFA World Cup 2026 prediction model', fontsize=15, fontweight='bold', color='white', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'wc2026_win_probabilities.png'), dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()

# per-group heatmaps
fig2, axes2 = plt.subplots(3, 4, figsize=(24, 14))
fig2.patch.set_facecolor(BG)
for i, g in enumerate(sorted(GROUP_TEAMS)):
    ax = axes2.flatten()[i]
    gd = (res[res['group'] == g][['team', 'champion_prob', 'final_prob', 'sf_prob']]
          .sort_values('champion_prob', ascending=False).set_index('team')
          .rename(columns={'champion_prob': 'Champ%', 'final_prob': 'Final%', 'sf_prob': 'Semi%'}))
    sns.heatmap(gd, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax, cbar=False,
                linewidths=0.8, linecolor=BG, vmin=0, vmax=25, annot_kws={'size': 9})
    ax.set_title(f'Group {g}', fontweight='bold', fontsize=11, color='white', pad=5)
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.tick_params(axis='x', labelsize=8, colors='white')
    ax.tick_params(axis='y', labelsize=9, colors='white')
fig2.suptitle(f'Tournament probabilities by group ({N_SIMS:,} simulations)',
              fontsize=14, fontweight='bold', color='white', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'wc2026_group_heatmap.png'), dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()

# feature importance
fig3, ax3 = plt.subplots(figsize=(11, 8))
fig3.patch.set_facecolor(BG)
ax3.set_facecolor(PANEL)
imp = pd.Series(final_models['xgb'].feature_importances_, index=FEATURES).sort_values()
imp_colors = ['#3498DB' if f.startswith(('elo', 'd_')) else
              '#2ECC71' if f.startswith('h_') else
              '#E74C3C' if f.startswith('a_') else '#F39C12' for f in imp.index]
ax3.barh(imp.index, imp.values, color=imp_colors, edgecolor=BG, linewidth=0.5)
ax3.set_xlabel('Feature importance (XGBoost gain)', fontsize=11, color='white')
ax3.set_title('Feature importance, match outcome model', fontsize=12, fontweight='bold', color='white', pad=10)
ax3.tick_params(colors='white')
for sp in ('top', 'right'): ax3.spines[sp].set_visible(False)
for sp in ('bottom', 'left'): ax3.spines[sp].set_color('#444')
ax3.legend(handles=[mpatches.Patch(color='#3498DB', label='Elo / difference features'),
                    mpatches.Patch(color='#2ECC71', label='home team form'),
                    mpatches.Patch(color='#E74C3C', label='away team form'),
                    mpatches.Patch(color='#F39C12', label='context (venue, importance, rest)')],
           fontsize=9, facecolor=BG, labelcolor='white', loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'wc2026_feature_importance.png'), dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()

# validation results
fig4, ax4 = plt.subplots(figsize=(11, 7))
fig4.patch.set_facecolor(BG)
ax4.set_facecolor(PANEL)
MODEL_COLORS = {'elo_lr': '#888888', 'lr': '#2ECC71', 'xgb': '#E74C3C', 'pois': '#9B59B6', 'ens': '#3498DB'}
for m in MODEL_NAMES:
    vals = [ll_table[m][y] for y in VAL_WCS]
    ax4.plot(VAL_WCS, vals, marker='o', label=f"{LABELS[m]} (mean {np.mean(vals):.3f})",
             color=MODEL_COLORS[m], linewidth=2.2 if m == 'ens' else 1.4,
             alpha=1.0 if m == 'ens' else 0.75)
ax4.set_xticks(VAL_WCS)
ax4.set_xlabel('World Cup (walk-forward test fold)', fontsize=11, color='white')
ax4.set_ylabel('Log-loss (lower is better)', fontsize=11, color='white')
ax4.set_title('Walk-forward validation, log-loss by tournament',
              fontsize=12, fontweight='bold', color='white', pad=10)
ax4.legend(fontsize=9, facecolor=BG, labelcolor='white')
ax4.tick_params(colors='white')
ax4.grid(alpha=0.15)
for sp in ('top', 'right'): ax4.spines[sp].set_visible(False)
for sp in ('bottom', 'left'): ax4.spines[sp].set_color('#444')
plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'wc2026_validation.png'), dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()

for f in sorted(os.listdir(FIGS)):
    print(f"  outputs/{f}")
print("  data/processed/wc2026_predictions.csv")
print("  data/processed/team_strength_2026.csv")

print("\n" + "=" * 60)
print(f"selected model: {' + '.join(BEST_COMBO)}  (walk-forward log-loss {combo_ll[BEST_COMBO]:.4f})")
print("top 5 championship probabilities:")
for idx, r in res.head(5).iterrows():
    print(f"  {idx}. {r['team']:<22} {r['champion_prob']:.1f}%")
