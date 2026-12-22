# When nearby airports lose capacity together

Code for *When nearby airports lose capacity together: The value of substitution on the worst service days*.

## Reproduce the exhibits

Use Python 3.11 in an isolated environment. Run the following commands from the repository root. Check the SHA-256 manifest before regenerating results. The figure scripts use the saved tables and require no solver runs.

```text
python -m pip install -r requirements.txt
python src/revision/exhibits.py
```

The script writes seven figures in both editable SVG and searchable PDF formats and generates the LaTeX tables in `article/revision/source/`. The files `datasum.csv`, `us_cancel_cause.csv`, and `rho_fits.csv` in `results/plotdata/` contain the sample counts, the United States (US) cancellation summary, and the fitted model parameters, respectively. The small-network benchmark in `selection.csv` and the two national transfer tables use different service models and evaluation periods.

## Public analyses

```text
python src/revision/audit.py --public --smoke
python src/revision/audit.py --public
python src/revision/calendar_checks.py US --smoke
python src/revision/calendar_checks.py US
python src/revision/calendar_exhibits.py
python src/revision/neighbourhood.py US --smoke
python src/revision/neighbourhood.py US
python src/revision/agreements.py US --smoke
python src/revision/agreements.py US
python src/revision/agreement_exhibits.py
python src/revision/transfer.py US --checked-run
python src/revision/enumerate_sets.py --smoke
python src/revision/enumerate_sets.py
```

The first two commands use the daily US loss arrays to recompute the decomposition and the effects of omitting consecutive days. They save the results in `results/revision/public_check/`. In `tails.csv`, losses are shares of daily demand. The suffix `_ref` denotes the mean across permutations, and `_gap` denotes the recorded value minus that mean. The `single`, `fixed`, and `reorder` columns correspond to the three components in the manuscript. In `deletions.csv`, the bounds are the smallest and largest ratios obtained by deleting consecutive days. Compare the public results with the US rows in the combined tables.

For each year, the paired analysis uses the recorded calendar and the first 20 permutations in the corresponding core file. The plan at 0 km retains all direct flights and hub connections. The plan at 100 km uses the same airport states and the results saved in the core file. A separate check rotates monthly sequences independently for each airport. Each `paired_*.csv` file contains one annual summary per draw. Loss, the gain on the original worst days, the offset from reselecting days, and the net gain are shares of total daily demand. In the `rotated` column, row 0 gives the recorded tail loss at 100 km. Rows 1 to 20 give the losses under rotation. The script `calendar_exhibits.py` converts loss shares to percentages and calculates standard errors across draws.

The neighbourhood analysis links monitored airports within 100 km of each other. It applies the monthly permutation of the first airport in each connected component to all airports in that component. Both plans face identical daily states. The 20 paired differences compare independent and grouped permutations. For each seven-day deletion, `weeks_US.csv` compares the recorded gain with the mean of the 20 gains under independent permutations. The program retains seven additional order statistics for each plan. To bound the daily loss, it scales direct flight frequencies by the smaller of the remaining capacity fractions at the two endpoints. The unserved demand in this feasible allocation gives an upper bound on the optimal loss. The program skips a date when its upper bound falls below the cutoff. The smoke test compares the retained values with those from full optimisation.

Each bilateral agreement permits a switch in either direction at one end of a journey. The `Routes` criterion counts compatible alternatives. The `Spare` criterion sums normal spare capacity, capped by demand on each original route. The `Normal` and `Joint` criteria match daily shortages to normal and same-day spare capacity, respectively. The program scores each pair separately on the 2025 network. It then allocates demand across all routes authorised by the selected agreements. In `agreements_US.csv`, `gain` and `maximum` are shares of daily demand, and `share` is their ratio. The `Single` results allow one change of airport per journey. The `Monitored` results also require both partner airports to be monitored. The full plan permits changes at both ends. The `*_China.csv` files contain aggregate results. Reproducing the calculations for China requires authorised inputs.

The transfer script launches a separate national run. It checks the baseline, unchanged allocations, and complete restoration before processing full years. `response.py` keeps the original service footprint fixed. `priority.py` calculates nine ranking rules. `transfer_US.csv` and `transfer_China.csv` report relative reductions, one row per rule, direction, budget, strength, and tail level. Protection strength is the fraction of lost capacity returned. Each country's forward comparison uses the 2024 operating conditions to select airports and the 2025 conditions to evaluate the selection on the 2025 network.

The script `src/ress/08_benchmark.py` generates one network for each of 400 seeds in each of three designs. Use `--smoke` for a reduced run before regenerating `results/benchmark/bench_full.csv`. `curves.py` supplies the recovery criteria. `enumerate_sets.py` evaluates the updated portfolios and writes `results/revision/selection.csv`. Efficiency is the share of the best attainable reduction. `exhibits.py` matches records by design and seed, then resamples the seeds to estimate paired intervals. Run full analyses on a working copy to preserve the original files.

## Upstream data and access

The US inputs derive from the US Bureau of Transportation Statistics [Reporting Carrier On-Time Performance and T-100 Domestic Segment](https://www.transtats.bts.gov/) records. Airport locations are from [OurAirports](https://ourairports.com/data/). To rebuild from monthly data, put the on-time archives in `data/external/bts/bts_on_time_YYYY_MM.zip` for January 2024 to December 2025 and supply the 2025 Domestic Segment data under `data/external/t100/`. `src/ress/us_01_states.py` builds state matrices and cancellation counts. `us_02_network.py` builds the network. Processed US files are included. Load serialised objects only from a trusted source.

Run `04_run.py` in `src/ress/` with environment variables `REGION=us`, `NETWORK=network_us.pkl`, `YEAR=2024` or `2025`, `R_SHF=200`, `R_TAIL=50`, and a suitable value for the worker limit `NPROC`. Use `--smoke` first. `07_depmodels.py` and `depmodel.py` generate synthetic-calendar analyses. `10_pairs.py` computes second-order average losses. `11_sens.py` evaluates fixed network variants. The US results and combined aggregate inputs needed for the figures are included. The model estimates unmet demand and gains from protection using these inputs.

The Civil Aviation Administration of China controls access to Chinese flight records. China-specific flight records, derived networks, daily airport states, and event-level arrays are excluded. The China scripts require independently authorised local inputs. Combined outputs provide study-level summaries only. Third-party data retain their providers' terms. The licence applies to the code.
