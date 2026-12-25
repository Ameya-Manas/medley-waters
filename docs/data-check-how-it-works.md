# How the data check works (`mw check`, and the warnings in `mw train`)

Cross-validation answers one question: how well does the model predict rows *like these*?
That is only useful if the rows to predict later are like these. This page explains the four
common ways in which they are not, how mw finds them, how to validate by time, what we
measured, and what else could have been done. The rules are SPEC DC-1 to DC-7 and V-7; the
code is [`checks.py`](../src/medley_waters/data/checks.py) and
[`validation.py`](../src/medley_waters/ray_backend/validation.py).

- [1. Four ways a table fools you](#1-four-ways-a-table-fools-you)
- [2. Using it](#2-using-it)
- [3. How each one is found](#3-how-each-one-is-found)
- [4. Validation by time](#4-validation-by-time)
- [5. Measured](#5-measured)
- [6. What it misses](#6-what-it-misses)
- [7. The alternatives](#7-the-alternatives)

---

## 1. Four ways a table fools you

| | Example | In cross-validation | In real use |
|---|---|---|---|
| **Leak** | `collection_fees` when predicting who will not repay a loan | the fees give the answer away | no fees yet when you decide |
| **Formula** | `casual + registered` when predicting all bike rentals | a perfect score | the parts are as unknown as the sum |
| **Groups** | ten scans per patient | the model recognises the patient | a new patient |
| **Time** | three years of sales, split at random | the model has seen the days around each test day | tomorrow has no days after it |

On small tables made for this purpose the difference was large: AUC 0.97 in cross-validation against
0.83 in use for the leak, and 1.00 against 0.58 for the patients.

None of these is a mistake in the table. Whether `collection_fees` is a leak depends on *when*
you predict, and the table does not say. That is why the check asks questions and changes nothing.

## 2. Using it

```bash
mw check loans.csv --target defaulted                           # findings, questions, a careful command
mw check loans.csv --target defaulted --new-data january.csv    # ... with a sample of the rows to predict
```

`--new-data` is the best help you can give. It settles whether a column exists yet, whether the
patients are new, and whether the dates are later.

`mw train` runs the same check and prints only the warnings (`--no-check` skips it). The result is
stored under `data_check` in the model's `report.json`. In Python: `mw.check_data(df, "defaulted")`.
AI assistants get a `check_data` tool from `mw mcp`, with the instruction to put the questions to you.

| Answer | Option of `mw train` |
|---|---|
| "No, that column is not known yet" | `--drop fees` |
| "Yes, there will be new patients" | `--group-col patient_id` |
| "Yes, I predict the future" | `--time-col date` |

## 3. How each one is found

**Leaks: one column alone.** Every column gets a small model of its own, scored on rows it did not
see. Real columns share the work, so a leak stands out in one of three ways:

- it is almost perfect (0.98 or more on a scale from 0, guessing, to 1);
- it is strong (0.70) *and* far above the others (a step of 0.30). Several leaks side by side are
  common, so the step is looked for after the first, second, third ... column;
- some of its values appear for one answer only. `final_survey_reason` is empty for most customers,
  but whoever has one has left. Its overall score is modest, so the first two rules miss it.

For text, only *whether it is filled in* is tested. Weaker signs are notes, not warnings: one column
well ahead of the others, or a quick model on all columns that is nearly perfect.

**Formulas.** Least squares on the strongest columns, on the values (sums) and their logarithms
(products). It counts only if it hits 95% of the rows exactly.

**Groups and time: measure the false promise.** A column called `store` is no proof of a problem. So
the check predicts the *same* test rows twice, with equally many training rows:

```
patients   A A A B B B C C C D D D          test on one row of A and one row of B
model 1    learns from the other rows of A and B, and some of C and D
model 2    learns from C and D only
```

If model 1 is clearly better, a random split promises too much, and the difference says how much. "Clearly" means at least 0.02 and three standard errors, counted per patient and not per row:
ten rows of one patient are not ten independent observations. For dates, model 1 learns from the same
period and model 2 from earlier rows only.

**Small things.** Row counters, constant columns, copied rows (beyond what chance gives in a
table with few different values), classes with too few rows.

## 4. Validation by time

`--time-col date` sorts the rows and cuts them into blocks. With five tests:

```
block        1     2     3     4     5     6
test 1     learn TEST
test 2     learn learn TEST
test 3     learn learn learn TEST
test 4     learn learn learn learn TEST
test 5     learn learn learn learn learn TEST      <- "the latest test alone"
```

Rows of the same moment are never split. Above 50,000 rows (or with `--cv 0`) there is one test, on the
latest 20%. The final model is trained on all rows.

- **The mean of the five tests picks the model.** One test alone is noisy.
- **The latest test is printed too.** The first tests learn from few rows, so their mean tends to be too
  low. The last one has the newest rows and nearly all the data, like real use.
- **The date itself stays a feature.** Trees cannot continue a trend beyond the dates they saw; if the
  date does harm, `--drop date --time-col date` orders by it without learning from it.
- **`--time-col` or `--group-col`, not both.** Choose what matches your use.

## 5. Measured

**On tables not used while building (38 public tables, one run).** We set the limits on 15 other tables.

| | Result |
|---|---|
| 8 tables with a problem we knew of | 4 warnings, 1 note, 3 missed |
| 30 other tables: warnings about a leak, groups or time | 2. One was wrong (`Age_of_Driver` taken for the name of a driver), one was right (the target is calculated from `Year_of_decision`) |
| 30 other tables: warnings about copied rows | 5. The copies exist; whether they matter depends on the table |
| Time | about 0.6 s for a typical table, 15 s for 5.5 million rows |

- Warned: GPU kernel timings (three other timings of the same run), medical charges, customer churn (all
  five leaking columns, no other), avocado prices (dates).
- Note only: taxi tips (`total_amount` includes the tip, but the fare varies more than the tip does).
- Missed: see [section 6](#6-what-it-misses).
- The wrong warning is fixed since, and dates are no longer looked at as leaks. The numbers above are from before
  both changes, so that they stay a fair test; a second run differed in that one warning only.

The 8 problems are the ones that the TabReD paper and others documented, or that the column names make
plain. The other 30 tables may hold problems that nobody has described. So this says that the check finds the
coarse cases and seldom cries wolf; it does not say that a table without a warning is clean.

**Does validation by time tell the truth?** We hid the latest 20% of three dated tables, estimated the
score from the rest in three ways, and then looked (R2, one LightGBM model, one run per table):

| | Random folds | Mean of the tests by time | Latest test alone | Truth |
|---|---|---|---|---|
| Bike rentals per hour | 0.957 | 0.816 | 0.896 | 0.909 |
| Avocado prices | 0.943 | 0.718 | 0.540 | 0.628 |
| Shop sales (40,000 rows) | 0.648 | 0.536 | 0.610 | 0.615 |

Random folds were too good every time, by 0.03 to 0.32. The mean by time was off by 0.08 to 0.09, too low
twice. The latest test was off by at most 0.09 and came closest in all three, which is why mw prints it. Three
tables are few: take it as a sign, not a law.

## 6. What it misses

- **A leak that is only a good column.** In bank marketing, `duration` (the length of the sales call) is
  known only after the call. It scores 0.58 and an interest rate next to it 0.55. No statistic can tell
  them apart; only the question "when do I know this?" can.
- **Dates and people that do not look like it.** In the electricity table the date is a number from 0 to
  1. In the eye movement table a reader's sentence is spread over many rows, and no column names it clearly.
- **Leaks spread over several columns**, unless together they are nearly perfect (a note).
- **Mistakes made before the table existed**, such as averages calculated over all rows.
- **A date that is itself known too late.** In hotel bookings the check proposes to order by
  `reservation_status_date`, the day on which the outcome was recorded. The arrival date would be right.

So read the column list once yourself and ask of each column: *do I know this at the moment I predict?*

## 7. The alternatives

| Alternative | What it is | Why it is not the default |
|---|---|---|
| **Fixed limits on one column** (DataRobot warns at a Gini score of 0.85 and removes the column at 0.975) | simple and well tried | Good columns can be strong. Comparing a column with the others allows a lower limit with few false alarms. mw never removes a column by itself |
| **Names** (`_id`, `date`, "status") | cheap | Names lie in both directions. mw uses them only to choose what to measure |
| **A language model reads the column names** | knows that a call's length is known only after the call | On six test tables a 4B model found 4 of 6 problems and a 2B model 1, plain code 6. It could help with exactly what [section 6](#6-what-it-misses) lists. Planned for the agent, on top of the measurements |
| **Adversarial validation**: can a model tell training rows from new rows? | finds any difference between two tables | Needs the new rows, and says *that* they differ, not whether it costs accuracy |
| **Time folds with a gap or a sliding window** | a gap keeps days next to each other apart; a window forgets old data | Both need a number that only the user knows. Good candidates for later |
| **Purged and combinatorial folds** (finance) | many paths through time, for overlapping labels | Rarely needed outside finance |
| **Groups and time together** | new patients *and* later dates | Leaves few rows to learn from. Choose the one that matters more |
| **Deepchecks, Great Expectations, ydata-profiling** | broad data quality reports | Many checks to read and a heavy dependency for the few that matter here |

Sources: [DataRobot's data quality checks](https://docs.datarobot.com/en/docs/reference/data-ref/data-quality-ref.html),
[TabReD](https://arxiv.org/abs/2406.19380) (11 of the academic tables it looked at contain leaks),
[Which Leakage Types Matter?](https://arxiv.org/abs/2604.04199) (how much each kind changes the score).
