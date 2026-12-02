# Market Lens — Joint Ensemble Stock Forecaster

A local Flask + vanilla-JS dashboard, modelled on the original Keras notebook. All stocks are fed into **one** network as input channels: the close, volume, high and low of every stock. The network predicts every stock's future change at once. An ensemble of such networks is trained, and each member draws a random architecture (SpatialDropout + SeparableConv1D) and its own random validation split, then stops when validation loss stops improving. The ensemble is first graded on hidden recent months, then retrained on all data for today's forecast.

> **Status:** working prototype. Saved data loads automatically, with data checks per stock. The joint PyTorch ensemble trains with live learning curves. The hidden-months test includes a "follow the best picks" simulation, and final training runs on all data.

---

## 1. Goal

1. Train **ensembles**: each member gets its **own random ~20 % validation split** and **stops when validation loss stops improving**.
2. Use **all stocks as input channels** of one model (with dropout over channels), as in the original notebook, instead of one model per stock.
3. Compare ensemble groups over **different context windows** (number of past days, e.g. 16 / 32 / 64).
4. **Two phases:**
   - **Evaluation**: hide the most recent 1–5 months, train only on what came before, forecast the hidden months and compare with reality.
   - **Final**: train on **all** data and forecast from today.

## 2. Architecture

```
Browser (templates/index.html + static/app.js + static/charts.js + static/style.css)
   │  JSON over fetch(); long runs are background jobs polled every 0.8 s
   ▼
app.py (Flask) ─ validation, data status/preview, job runner (evaluate / final)
   ├─ joint_model.py  panel alignment, windows, mirrored copies, random SeparableConv1D nets,
   │                  per-member random split + early stopping, evaluation, final refit
   ├─ predictor.py    fetch_history (cache-first Yahoo download), ForecastError
   │                  (also still contains the older per-ticker models, no longer used by the UI)
   └─ data_cache.py   SQLite: daily bars + fetch log (when each ticker was last downloaded)
                          ▲
                          └─ yfinance, only for data not yet saved or on refresh
```

### API

| Endpoint | Purpose |
|---|---|
| `GET /api/data/status?tickers=…&period=…` | What is saved locally per ticker, whether it covers the period, and how long ago it was fetched (no Yahoo calls) |
| `GET /api/data/history/<ticker>?period=…` | Saved bars and data-quality checks for the preview panel |
| `POST /api/fetch` | Download missing tickers, or refresh with `refresh_data: true` |
| `GET /api/trends/status?terms=…` | Which Google Trends terms are saved, how old, and whether they have usable volume (no Google requests) |
| `POST /api/trends/fetch` | Background job that downloads missing (or, with `refresh`, all) terms from Google, one at a time, slowly |
| `POST /api/evaluate/start` | Start a hidden-months test job (joint model) |
| `POST /api/train/start` | Start a final-training job (joint model) |
| `GET /api/jobs/<id>?since=n` | Job status and new progress events (`data_ready`, `member_start`, `epoch`, `member`, `ticker_done`); the result when finished |
| `POST /api/jobs/<id>/cancel` | Stop a job after the current epoch |
| `POST /api/jobs/<id>/skip` | Discard one ensemble member, or end it early keeping its best weights (`action`: `discard` / `stop`) |
| `GET /api/jobs/<id>?partial_since=n` | Also returns the latest **preliminary result** (grade or forecasts from the members finished so far) when it is newer than version *n* |

## 3. Workflow

1. **Data.** Saved prices load automatically when the page opens or the watchlist changes. A banner says whether everything is loaded, whether some stocks are missing (**Fetch missing**), or whether data is older than **2 hours** or of unknown age (**Refresh now**). Click any stock to see its close price with the high–low band, its volume, six data checks (missing values, gaps, >40 % jumps, close within high/low, zero volume, up to date) and the latest days.
2. **Define models.**
   - **Target:** average-price or final-day change, plus the forecast window.
   - **Inputs:** close (always on), plus volume, high and low.
   - **Training examples:** context windows, and mirrored ("inverted") copies.
   - **Ensemble:** member count, and the ranges each member's architecture is drawn from (spatial dropout, dropout, separable-conv blocks, dense units; the notebook's ranges by default). The page shows a diagram and three example members.
   - **Training:** validation share, patience, max epochs, batch size and learning rate.
3. **Evaluate.**
   - **Run:** pick 1–5 months to hide. One ensemble per context window trains on the data before them.
   - **Stock dependence:** for the stock you pick, which other stocks its prediction relies on. A permutation test shuffles one stock's prices across examples and measures how far every prediction moves (shown as a share that sums to 100% per stock, versus an even split). It is shown next to the plain daily-return correlation, with the correlation between the two measures. It describes what the trained model uses, not causation.
   - **Best-members comparison:** the grade of ensembles made of only the best *k* members, ranked by each member's own validation loss (known before the hidden months), next to using all members.
   - **Preliminary results:** every time a member finishes, the grade, strategy test and charts are recomputed from the ensemble so far and shown under a "Preliminary" banner, so one finished member already gives data.
   - **Per-member control:** each member row has **Stop & keep best** (end it now, keep its best weights) and **Discard** (drop it from the ensemble, also possible before it starts). The training settings also offer **auto-skip**: a member whose best validation loss is still above a limit (1.00 down to 0.95) after 5–24 epochs, or that ends above it, is discarded.
   - **Live view:** progress bar with ETA, the member currently training and its epoch, learning curves (validation and training loss, kept epoch marked) and a list of members with their random architectures.
   - **Results:** a verdict, summary cards and the **best-picks simulation** (top-K vs all stocks vs bottom-K vs hindsight, with a $10,000 growth curve). Per stock: predicted vs actual line and scatter charts. Across stocks: a best-to-worst bar chart and a details table.
Every step can be opened at any time, and **Step 4 can be run without Step 3** (it just notes that no hidden-months grade backs the forecasts). Missing prerequisites are explained when you press a run button, not by blocking navigation.

4. **Train final.** Each member finds its stopping epoch on a random split, then retrains from scratch on **all** data for that many epochs. The same live view is shown, followed by a ranked bar chart of every stock's forecast and a table.

### Google Trends (optional, off by default)

A switch in Step 1 adds weekly Google search interest for chosen terms (e.g. "recession", "layoffs") as extra input channels. While it is off, nothing else changes.

- **Fetching.** One request per term via the unofficial `pytrends` client (the official API is an application-only alpha). Each term gets 5 years of weekly data, is fetched ~15 s apart, and is saved in the same SQLite file; a refresh replaces the whole term so its 0-100 scale stays consistent. Google rate-limits (HTTP 429): the run waits, retries, then stops and keeps what is saved, so a later fetch resumes.
- **Alignment (no look-ahead).** Weeks run Sunday-Saturday. A week's value is used only from the first trading day after the week ends (the Monday after); the newest, partial week is never stored. Values are turned into a past-only z-score of `log1p(value)` against the previous 26 weeks, so the scale of each term drops out. The stock history is trimmed to where every term has a value (about 3 months are lost).
- **Choosing terms.** Ten ready-made groups (fear & macro, commodities & energy, tech & AI, health & pharma, consumer & travel, crypto, housing, geopolitics & defense, markets & investing, company names) can be added or removed with one click, or term by term; up to 60 terms. The starter list is a mix of 24 of them.
- **Click a term** in the Step 1 table to see its weekly search interest, the "how unusual" score the model actually sees (with the date each week becomes usable), data checks, and a comparison with any stock: weekly price plus a lead-lag chart of the correlation between the term's score and the stock's return k weeks earlier/later, with a noise band.
- **How did the Google data contribute?** In Step 3 a separate window shows: the share of all predictions that came from the search terms (vs an even split), **reliance** per term, and **usefulness** - whether the hidden-months error actually got worse when a term (or all terms) was shuffled across examples (positive means the model needed it) - plus which stocks lean on a chosen term and its lead-lag chart.
- **In the model.** Each usable term (terms with almost only zeros are ignored) is one extra channel after the stock channels. The dependence panel then lists search terms (🔍) as sources next to stocks.
- **Does it help?** Step 3 can train a second ensemble on the identical days without the search-term channels and compare the two grades. Because every run is random, the page keeps a tally of repeated comparisons with the same settings, and words results as "in this run", never as proof (one early run said +2.7 points, the next two said -0.3 and -1.3).

## 4. Modelling details

- **Alignment.** Stocks are aligned on shared trading days. A stock with less than 90 % coverage of the chosen period is left out with an explanation; choose a shorter period to include young stocks.
- **Inputs.** For a context window of *T* days the input is *T × (stocks × fields)*. Each window is min-max scaled per channel, as `normalize_min_max()` does in the notebook.
- **Target.** Relative change from the window's last close to the average (or final) close over the next *H* days. Each member standardises the targets per stock on its training data.
- **Mirrored copies.** Price channels become `1 − x` (high and low swap roles) and the target is negated. Mirrors are only added to the training side, so a validation example's mirror never leaks into training.
- **Network.** `Dropout1d` (= SpatialDropout1D) → `Dropout` → *n* × [depthwise + pointwise Conv1d, stride 2 → LayerNorm over channels → GELU] → Flatten → Dropout → Dense → GELU → LayerNorm → Dropout → Dense → GELU → (optional LayerNorm → Dense → GELU) → one output per stock.
- **Training.** AdamW with MSE loss. ReduceLROnPlateau halves the learning rate. Early stopping uses `min_delta = 1e-4` and restores the best weights.
- **Speed.** All 116 stocks × 4 fields (464 channels) over 5 years take about 2.5 s per epoch on CPU.

## 5. Differences from the notebook (deliberate)

- **Targets:** relative changes instead of globally min-max-scaled prices. Global scaling uses the future, and relative changes can be turned into prices and compared across stocks.
- **High/low bug fixed:** `create_dataset` fed the **latest** window's high and low (`[-time_steps:]`) into every example. Here each example uses its own window.
- **Validation:** Keras `validation_split=0.35` took the *last* 35 % of `[normal, inverted]`, so validation was mostly mirrored data and the same for every model. Here each member takes its own random split (default 20 %, 35 % selectable).
- **Member count:** `range(1, num_models)` trained one model fewer than `num_models`. Here the member count is exact.

## 6. Run locally

Double-click `start.bat` to run the app. On first launch, it creates `.venv` and installs the dependencies; later launches reuse that environment. If you update `requirements.txt`, update the environment with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Open <http://127.0.0.1:5000>. Settings and the watchlist are remembered in the browser. Price data lives in `data/market_data.sqlite3` (git-ignored).

Tests: `python -m unittest discover -s tests`

## 7. Roadmap ideas

1. **Purged validation.** Overlapping windows make random validation optimistic (validation loss stays near 1.0 while the test grade is the honest number). Drop training examples whose windows overlap a member's validation examples.
2. **Combine context windows** into one forecast, weighted by their Step 3 grade.
3. **Save trained ensembles and forecasts**, then score past forecasts against what happened.
4. **Rank metrics** across stocks (information coefficient, top-minus-bottom spread), since picking stocks depends on ranking.
5. **Cache hygiene.** Yahoo's adjusted prices are rescaled after dividends and splits. Periodically re-download full histories so old and new rows share one adjustment basis.

## 8. Disclaimer

Forecasts are experimental estimates, not promises or investment advice. Yahoo Finance data may be delayed.

---

## Questions to settle

Answered so far:
- **Model:** PyTorch, with all stocks as channels as in the notebook.
- **Time windows:** the number of days varies (context windows).
- **Backtest:** hide 1–5 months, train once before them.
- **Success measure:** price error vs a "no change" guess, plus the best-picks simulation.

Still open:
1. Keep **random** per-member validation exactly as specified, or switch to a purged/gapped random split, which gives more honest early stopping?
2. Should the ensembles for different context windows be **combined** into one forecast? If so, how: plain average, or weighted by the Step 3 grade?
3. Predict the **average** price over the window (as in the notebook) or the **final-day** close? Which forecast windows matter most?
4. Should final forecasts be **saved** and later compared with what actually happened?
5. Is the 118-stock list final? Young stocks such as CGAU limit how far back a 10-year history can go.
6. Local only, or hosted with a scheduled daily refresh and retrain?
7. What run time is acceptable for a full evaluation with all stocks (currently about 5–15 minutes for 5 members)?
