# berlin-transit-delay-prediction

Collects live departures of Berlin public transport from the public VBB API and trains a
model that predicts, from the timetable alone, how late a departure will be.

There is no public archive of historical delays for Berlin, only a live feed. So the project
has two parts: a collector that builds the history by polling the live feed, and a model that
learns from whatever the collector has saved.

The pipeline runs end to end, but the repository holds only about 37 minutes of real data.
That is far too little to train a useful model, and the results below say so. A meaningful
model needs the collector to run for several weeks.

## How it works

```
collect  ->  data/raw/departures_YYYY-MM-DD.csv   one row per departure per poll
build    ->  data/processed/dataset.parquet       one row per departure, with its final delay
train    ->  models/model.joblib, reports/        model, baselines, scores by line and by hour
```

### Collector

`client.py`, `collector.py`, `storage.py`. Every 60 seconds the collector asks
`GET /stops/{id}/departures` for each station in `config/stations.yaml` (ten large stations by
default) and appends the answers to a CSV file, one file per UTC day. CSV is used because
appending a few hundred rows a minute is cheap and a crash loses at most the batch being
written. The API needs no key. Rate limits and upstream errors (HTTP 429 and 5xx) are retried
with backoff. If a station still fails, it is logged and skipped, and the other stations in
that poll are kept.

### Labels and features

`features.py`. The same departure shows up in many polls, each time with the delay predicted
at that moment. The last observation is taken as the final delay, but only if it was made at
most 3 minutes before the vehicle left. A departure last seen earlier than that is dropped,
because its delay could still have changed. Cancelled trips and trips without realtime data
are dropped too.

The features are line, product (bus, tram, subway and so on), platform-level stop, direction,
hour, minute of day, weekday and a weekend flag, all taken from the scheduled time in Berlin
local time. Three optional weather columns (temperature, precipitation, wind speed) are joined
on the scheduled hour.

`build_dataset` accepts any weather object with an `hourly(start, end)` method. The
implementation in `weather.py` calls Open-Meteo, which needs no key either. Without
`--weather` the three columns are empty and the model treats them as missing.

### Model and evaluation

`model.py`. scikit-learn's `HistGradientBoostingRegressor` with absolute-error loss and native
categorical splits. It is compared with two baselines:

- `always_on_time`: predict a delay of 0 for everything.
- `line_median`: predict the median delay of the line in the training data.

The split is by time. The model is trained on the first 80% of departures and tested on the
last 20%. A random split would put departures from the same minutes on both sides and make
the score look better than it is.

`train` reports MAE, RMSE and the share of predictions within one minute, for the whole test
set (`reports/metrics.json`), per line (`reports/by_line.csv`) and per hour
(`reports/by_hour.csv`).

## How to run

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Collect. Without `--max-polls` it runs until you press Ctrl+C:

```bash
python -m transit_delay collect --interval 60 --max-polls 15
```

Build the dataset and train, here from the sample in the repository. Leave out `--input` to
use everything in `data/raw`:

```bash
python -m transit_delay build --input data/sample/departures_sample.csv.gz
python -m transit_delay train
```

Add `--weather` to `build` to join Open-Meteo weather (needs network access).

The API base URL and the User-Agent can be changed through environment variables; see
`.env.example`. `https://v6.bvg.transport.rest` has the same routes.

## Tests

```bash
python -m pytest -q
```

47 tests. They make no network calls: the HTTP client is tested against a recorded API
response (`tests/fixtures/departures_response.json`) through httpx's mock transport, and the
end-to-end test runs `build` and `train` on the committed sample. The tests that check that
the model beats the baselines use a synthetic table generated in `tests/conftest.py`, with a
delay that depends on line and hour by construction. It is labelled synthetic there and says
nothing about real transit. The GitHub Actions workflow in `.github/workflows/tests.yml` is
set up to run the suite on Python 3.11 and 3.13.

## Results

Everything here comes from `data/sample/departures_sample.csv.gz`, which is real data from
two short collector runs against `v6.vbb.transport.rest`:

| Run | Time (UTC) | Rows |
| --- | --- | --- |
| Saturday 19 Dec 2026 | 18:51 to 19:14 | 11,068 |
| Sunday 20 Dec 2026 | 09:56 to 10:10 (15 polls, one per minute) | 5,842 |

`build` reduces the 16,910 observations to 1,580 distinct departures. Of those, 32 were
cancelled, 49 had no realtime data and 658 had not left yet when the collector stopped. That
leaves 841 labelled departures. Their median delay is 0 minutes, the mean is 1.2 minutes and
the largest is 70 minutes.

`train` on these 841 rows (672 for training, 169 for testing):

| Model | MAE (min) | RMSE (min) | Within 1 min |
| --- | --- | --- | --- |
| always_on_time | 0.568 | 1.088 | 0.905 |
| line_median | 0.858 | 1.555 | 0.846 |
| gradient_boosting | 0.597 | 1.087 | 0.864 |

The model does not beat the "always on time" baseline here, and with this little data there
is no reason it should. The command also prints a warning that the data covers 0.69 days. The
test set is the last 169 departures, which all fall into one hour of one Sunday morning, so
the per-hour report has a single row and most lines in the per-line report have fewer than
five departures. These numbers show that the pipeline produces an evaluation. They do not show
how well delays can be predicted.

`build --weather` was also run once on the same sample. Open-Meteo returned values for all 841
rows (4.1 to 6.2 °C, no precipitation), and the model scored an MAE of 0.612. With two short
windows of nearly identical weather, that feature cannot be judged yet.

## Not run yet

- Training on enough data. The collector has to run for at least two weeks before the
  split covers every weekday and hour, and longer to see rain, snow or a strike. `train`
  warns as long as the data covers less than 14 days. To do it, leave
  `python -m transit_delay collect` running on a machine that stays on, then run
  `build --weather` and `train`. At the rate seen in the
  sample, about 390 rows per poll, that is roughly 560,000 rows or 125 MB of CSV per day
  for the ten stations.
- The Open-Meteo archive endpoint. Dates older than 90 days are requested from a different
  host. The request is covered by a test with a mocked response; no real call has been made.
- The BVG mirror (`v6.bvg.transport.rest`). Only the VBB host was used.
- The GitHub Actions workflow. It has not run, because nothing has been pushed. The suite has
  only been run locally, on Python 3.13.
- Hyperparameter tuning. The model uses fixed settings. Tuning on 841 rows would be noise.

## Limitations

- The label is the last delay forecast seen before departure, taken up to 3 minutes ahead. It
  is not a measured departure time. The API does not publish one.
- Each collection window is cut off at its end. A vehicle that is late when the collector
  stops has not left yet and is dropped, while punctual ones from the same minutes are kept.
  In a short run this pushes the labelled data towards on-time departures, and in the sample
  it affects the test set most, because the test set is the end of the second run.
- The features describe the timetable only. The model does not know how late the vehicle is
  running right now, which is the strongest signal for a short-term prediction. What it can
  learn is the typical delay of a line at a place and time.
- Departures are only observed while the collector runs. Gaps in collection are gaps in the
  data, and they cannot be filled afterwards.
- Cancelled trips are dropped, so the model says nothing about cancellations.
- The ten stations are large interchanges in the centre. Outer districts and small stops are
  not covered.
- Weather is one point for the whole city, at hourly resolution.
- `transport.rest` is a community-run wrapper around the operator's backend, with no uptime
  guarantee. A long collection run will have holes.

## Next steps

1. Run the collector for four weeks and repeat the evaluation, by line and by hour, with a
   test period of at least one full week.
2. Add the delay of the same trip at its previous stop as a feature, and compare against the
   schedule-only model.
3. Add a second baseline: the median delay per line and hour.
4. Predict cancellations as a separate classification problem.
5. Compact old raw CSV files into Parquet partitions so months of data stay small.

## Data sources

- Departures: [v6.vbb.transport.rest](https://v6.vbb.transport.rest/), a public REST API for
  VBB (Berlin and Brandenburg) transit data. No key or login. The timetable and real-time
  data belong to Verkehrsverbund Berlin-Brandenburg (VBB) and its operators; `transport.rest`
  is a community project and not an official VBB service. The API does not state a licence
  for real-time data, so check the VBB terms before reusing collected data outside this
  project.
- Weather: [Open-Meteo](https://open-meteo.com/). No key. Weather data by Open-Meteo.com,
  licensed under CC BY 4.0.

The files in `data/sample/` are a short extract of the departures data, kept so the tests and
the quick run work offline. The MIT licence below covers the code, not the data.

## License

MIT, see `LICENSE`.
