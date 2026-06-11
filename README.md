# World Cup 2026 Prediction Model

A model that predicts the 2026 FIFA World Cup. It builds Elo ratings from 49,000+
international matches going back to 1872, trains win/draw/loss models on top of them,
and runs 50,000 Monte Carlo simulations of the official tournament bracket to get
championship probabilities for all 48 teams.

Validated by walk-forward testing on the last five World Cups (2006–2022):
**log-loss 0.959**, close to the betting-market benchmark of roughly 0.95.

## Predictions (June 2026)

| Rank | Team | Champion | Final | Semifinal | Market odds |
|------|------|---------:|------:|----------:|------------:|
| 1 | Spain | 18.4% | 28.2% | 40.4% | 16.0% |
| 2 | Argentina | 15.8% | 25.0% | 37.2% | 9.5% |
| 3 | France | 9.3% | 16.2% | 28.4% | 16.2% |
| 4 | England | 7.8% | 14.1% | 24.6% | 10.9% |
| 5 | Brazil | 6.6% | 12.4% | 23.1% | 8.0% |
| 6 | Colombia | 4.7% | 9.6% | 17.8% | 1.5% |
| 7 | Portugal | 4.5% | 8.9% | 16.8% | 5.0% |
| 8 | Netherlands | 3.3% | 7.1% | 15.2% | 4.0% |

Full table for all 48 teams in `data/processed/wc2026_predictions.csv`.

![win probabilities](outputs/wc2026_win_probabilities.png)

## How it works

**1. Elo ratings.** A single chronological pass over every international match since
1872. K-factor scales with match importance (World Cup 60, continental finals 50,
qualifiers 40, friendlies 20), wins by larger margins move ratings more, and home
teams get a +100 rating bonus at non-neutral venues — the eloratings.net conventions.

**2. Features.** For each of ~40k training matches (1972 onward), features are computed
strictly from earlier matches, so there is no leakage: Elo of both teams and the
difference, last-10 form (win rate, goals for and against), venue, match importance,
and rest days. Sample weights decay with a 12-year half-life so the 1970s don't count
as much as the 2020s.

**3. Models and validation.** Trained and tested walk-forward: fit on everything before
each World Cup, test on that World Cup, repeat for 2006–2022. Four candidates plus
simple averages of them, with the final model picked by pooled out-of-fold log-loss:

| Model | Mean log-loss | Accuracy |
|-------|--------------:|---------:|
| Elo-only logistic regression (baseline) | 0.962 | 56.2% |
| Logistic regression (all features) | 0.961 | 57.8% |
| XGBoost | 0.991 | 56.2% |
| Poisson goal model | 0.960 | 57.8% |
| **LR + Poisson average (selected)** | **0.959** | — |

Two findings worth noting. XGBoost loses to logistic regression here — with a feature
as strong as Elo difference and only ~40k samples, the simpler models generalize
better. And random guessing scores 1.099, so most of the predictability gap between
naive and market-level is closed by Elo alone; the rest of the features buy the last
few points.

![validation](outputs/wc2026_validation.png)

**Out-of-sample accuracy.** `validate.py` is a harder, separate test: train only on
matches before a cutoff, then predict matches the model has never seen. On **2,673
competitive internationals from 2023–2026** (trained on pre-2023 data only):

- accuracy **62%** (random 33%, "pick the higher-Elo team" 61.7%)
- log-loss **0.843** vs a base-rate null of 1.056 — a clear, decisive edge
- and the probabilities are **well calibrated**: when the model says 25%, it happens
  ~27% of the time; when it says 75%, ~72%. The reliability curve sits right on the
  diagonal.

![calibration](outputs/wc2026_calibration.png)

(World Cup matches alone are the hardest subset — all good-vs-good — so per-tournament
log-loss is closer to ~0.96, in line with the betting market. The 2026 championship
numbers are honest probabilities, but the favorite genuinely only wins about 1-in-5.)

**4. 2026 team strength.** Current Elo (through June 9, 2026) plus last-10 form, with
ratings shrunk 15% toward a squad-market-value regression. Market value carries some
forward-looking information about squad quality that past results don't.

**5. Simulation.** The group stage uses the 72 actual scheduled fixtures with their
real venues, so Mexico, Canada and the US get home advantage in the right games. The
knockout stage follows the official bracket (FIFA matches 73–104), including the
constraint table for where third-placed teams can land. Host home advantage is
round-aware: Mexico and Canada host games only through the round of 16, after which
everything is played in the US. Knockout draws are split 50/50 (extra time and
penalties are close to a coin flip).

## Running it

```bash
pip install -r requirements.txt
python model.py        # full pipeline: ratings, validation, simulation, charts
python validate.py     # out-of-sample accuracy test + calibration chart
```

`model.py` takes about a minute. It retrains everything, reruns the walk-forward
validation, simulates the tournament 50,000 times, and regenerates the charts.

```
model.py                  the whole pipeline
validate.py               out-of-sample accuracy / calibration test
data/raw/                 input data (see sources below)
data/processed/           predictions and team strength tables
outputs/                  charts
```

## Data

- [martj42/international_results](https://github.com/martj42/international_results) —
  49k+ international matches from 1872 to the present, including the 2026 fixture list
- FIFA rankings (June 2026), squad market values (Transfermarkt estimates), and
  pre-tournament betting odds, compiled into the small CSVs in `data/raw/`

## Limitations

- No player-level data: injuries, suspensions and actual lineups are invisible to it
- Squad market values enter through one hand-tuned weight rather than a fitted one,
  since historical values weren't available to train on
- Draws are the hardest class; the Poisson component helps but draw calibration is
  still the weakest part
- The betting market is a hard benchmark to beat — it prices in news the data can't see

---

*Bhishma Gaudani — Stony Brook University*
