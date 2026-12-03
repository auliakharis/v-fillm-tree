# How the benchmark generator works

This document follows the question generator from start to end: where the company data comes from, how a question
is built from it, how the answer is computed, and what ends up in the files the benchmark reads. The code is in
`script/generator-pipeline/`; the configuration files are in `configs/`; everything it writes goes to `output/`.
For a quick list of commands and flags, see `script/generator-pipeline/readme.md`.

---

## 1. The big picture

The generator works in two stages. Stage 1 produces a **spreadsheet**: one row per company per year with financial
line items. Stage 2 samples **questions** about that spreadsheet and computes their answers exactly, so every
question has a ground truth that does not depend on any model.

```
 STAGE 1: spreadsheet                               STAGE 2: questions (2-generate-questions.py)
 ──────────────────────                             ───────────────────────────────────────────
 synthetic   1-generate-data.py      ─┐             spreadsheet CSV + configs/concept_metadata.json
 real        1-fetch-real-data.py    ─┼─► <ds>_company_data.csv / .json
 counterfact 1-perturb-real-data.py  ─┘                 │
                                                        ▼
                                                    atoms: one per filled cell (company, year, concept, value)
                                                        │
                              ┌─────────────────────────┴──────────────────────────┐
                              ▼                                                    ▼
                    --mode random                                         --mode metrics
          random operator tree over cells                      a financial metric × a question pattern
                              │                                                    │
                              └──────────────► bound expression tree ◄─────────────┘
                                                        │
                                   evaluate → answer;  render → question text
                                                        │
                                                        ▼
                    <ds>_..._questions.csv / .json        single-turn questions
                    <ds>_..._questions_multiturn.json     the same questions split into turns
```

Three datasets go through this, each in its own folder under `output/`:

| Dataset | Companies | What it tests |
|---|---|---|
| `synthetic` | 15 invented companies | reading and arithmetic on numbers no model has seen |
| `real` | 10 real US companies, from SEC 10-K filings | the same on real figures (which a model may have memorised) |
| `counterfactual` | the same 10 real companies, every number moved 10–30% | whether a model reads the sheet or recalls the real figures |

All datasets cover the years 2020–2025 and use the same columns, so stage 2 is identical for all three.

---

## 2. Stage 1: building the spreadsheet

### 2.1 Columns

Every spreadsheet has the same columns. Identity columns: `company_name`, `ticker`, `sector`, `country`, `exchange`,
`year`. Numeric line items (amounts in millions of USD unless noted):

| Income statement | Balance sheet | Other |
|---|---|---|
| `revenue` | `total_assets` | `capex` |
| `cost_of_goods_sold` | `total_liabilities` | `dividends_paid` |
| `operating_expenses` | `total_equity` | `shares_outstanding` (millions of shares) |
| `non_operating_expenses` | `cash` | `stock_price` (USD; synthetic only) |
| `income_tax` (a **rate**, e.g. 0.21) | `accounts_receivable` | `employees` (synthetic only) |
| | `inventories` | |
| | `short_term_investments` | |
| | `current_liabilities` | |

Totals such as gross profit, operating income, net income or current assets are deliberately **not** columns: they
are what the questions ask the model to compute.

`configs/concept_metadata.json` describes each numeric column for stage 2: its semantic type (`amount`, `rate`,
`count`, `price`), its unit, which statement it belongs to, and whether it is a **component** of a larger total
(`cash`, `accounts_receivable`, `inventories` and `short_term_investments` are components of `current_assets`).

### 2.2 Synthetic data: `1-generate-data.py`

Companies come from `configs/companies.json` (name, ticker, sector, country, exchange). For each company:

1. A starting revenue is drawn between 5,000 and 500,000 (range in `configs/yearly_numeric_cols.json`).
2. Each year, revenue grows by a random −8% to +20%.
3. The other items are derived from revenue with random but realistic proportions, so the rows are internally consistent:

| Item | Rule |
|---|---|
| cost of goods sold | 30–75% of revenue |
| operating / non-operating expenses | 5–25% of revenue each |
| total assets | revenue ÷ asset turnover, turnover 0.3–1.5 |
| equity and liabilities | assets split by a debt-to-equity ratio of 0.3–3.0, so assets = liabilities + equity |
| cash | 3–25% of assets |
| accounts receivable | 4–14% of revenue |
| inventories | 2–15% of cost of goods sold |
| short-term investments | 1–15% of assets |
| current liabilities | 25–50% of liabilities |
| dividends | 0–40% of net income (never negative) |
| capex | 2–10% of revenue |

`--seed` (default 42) makes the data reproducible; `--factor` scales revenue, shares, price and employees.
Outputs in `output/synthetic/`: `synthetic_company_data.csv` (read by stage 2), `synthetic_company_data.json` (the
same rows, shown to the model by the benchmark), `schema.json` (column descriptions) and `atoms.json` (see §3).

### 2.3 Real data: `1-fetch-real-data.py`

Companies and their SEC identifiers (CIKs) are in `configs/real_companies.json`: Apple, Microsoft, Johnson & Johnson,
Pfizer, Caterpillar, Deere, Walmart, Target, Coca-Cola and Exxon Mobil. For each company the script downloads the
XBRL "company facts" file from SEC EDGAR (free, but the SEC requires a contact in `SEC_USER_AGENT`) and fills each cell
as follows:

- Only facts from annual reports (`10-K`, `10-K/A`) are used.
- **Year** = the calendar year in which the fiscal year ends (Apple's year ending September 2023 is 2023). A 52/53-week
  year that ends in the first week of January counts as the year before.
- Flow items (revenue, capex, …) must cover one full fiscal year (350–380 days); balance-sheet items are read at the
  fiscal year end.
- Each item has a list of XBRL tags tried in order; the first one with a value wins. If the same period was reported in
  several filings (restatements), the latest filing wins.
- Nothing found → the cell stays **blank**. Blank cells become no atom (§3), so no question ever uses them.

Three columns are computed so that the totals the questions ask for match the filing exactly:

```
operating_expenses     = revenue − cost_of_goods_sold − operating income (as filed)
non_operating_expenses = operating income − pretax income (as filed)
income_tax (rate)      = income tax expense ÷ pretax income
```

If a company does not tag total liabilities, it is computed as assets − equity. `stock_price` and `employees` are not
in the filings and stay blank, so price-based metrics only exist on synthetic data. Values are converted to millions.
`--sources` also writes `real_company_sources.csv`: the tag, filing and date behind every number.

### 2.4 Counterfactual data: `1-perturb-real-data.py`

Takes the real spreadsheet and multiplies **every numeric cell by its own random factor** of 1 ± 10–30% (random size,
random sign; `--seed`, `--min-change`, `--max-change`). Because each cell gets its own factor, ratios such as margins
change too, not only amounts. Company names, years, row order and blank cells stay exactly as in the real file. That
matters in stage 2: a cell is identified by its row number and column (§3), so the same identifier points to the same
company-year in the real and the counterfactual sheet, and a question can be evaluated on both.

---

## 3. Atoms: the unit everything is built from

Stage 2 reads the spreadsheet CSV and turns **every filled numeric cell into an atom**:

```
key            "44_capex"          row index + column: unique, and identical across real/counterfactual
concept        "capex"
entity         "Target Corp"
period         "2022"
value          3544.0
semantic_type  "amount"            from concept_metadata.json
unit           "M_USD"
parent_concept / role              e.g. cash is a "component" of "current_assets"
```

A `Store` indexes the atoms by company, year and concept, so stage 2 can ask for "an amount for Target in 2022" or
"every year of Target's capex". Leaves of an expression tree point to atoms by key; the evaluator looks the values up.

---

## 4. Stage 2, mode 1: random-tree questions (`--mode random`)

Random mode builds an arithmetic expression from spreadsheet cells, without asking for any named financial ratio. It
tests whether a model can read the right cells and carry out nested operations. Each question goes through six steps;
if any step fails, the sample is thrown away and a new one is drawn (up to 1,000 attempts per question).

### 4.1 Sample a template tree (`core/tree.py`, `Expr.sample_tree_with_rejection`)

A **template** is a tree shape with typed slots but no data yet. For each question the generator first draws:

- a target depth, evenly between `--depth-min` and `--depth-max` (default 1–7);
- a probability of using named concepts, evenly between `--derived-prob-min` and `--derived-prob-max` (default 0.10–0.60).

Then it grows the tree top-down. The root is a **ratio tree** with probability `--ratio-root-prob` (default 0.2),
otherwise an **amount tree**:

- **Amount tree.** At every level there is a 35% chance to stop early with a terminal. Otherwise one operator is
  chosen: `sum`, `diff`, `mul` (an amount times a ratio sub-tree), or a time aggregate `min` / `max` / `avg`.
- **Ratio tree.** Either `ratio(amount, amount)` or `growth(X, X)`: the growth rate of one quantity between two years.
- **Terminal.** A slot for one spreadsheet amount, or, with the drawn probability, a **named derived concept** such as
  gross profit. A derived concept is only allowed if its own depth fits in the remaining depth.

The named derived concepts (`DERIVED_CONCEPTS` in `core/tree.py`) are standard accounting totals built from columns:

```
gross_profit         = revenue − cost_of_goods_sold
operating_income     = gross_profit − operating_expenses
pretax_income        = operating_income − non_operating_expenses
income_tax_expense   = pretax_income × income_tax
net_income           = pretax_income − income_tax_expense
current_assets       = cash + accounts_receivable + inventories + short_term_investments
longterm_assets      = total_assets − current_assets
longterm_liabilities = total_liabilities − current_liabilities
```

**Protected forms.** These concepts are "protected": a tree that spells one out by hand (e.g. `revenue −
cost_of_goods_sold` without naming it) is rejected. Such a question would describe gross profit in a roundabout way;
it must name it instead.

**Balancing named concepts.** The generator keeps the share of questions that contain a named concept close to the
middle of the probability range (default 35%): when the share so far is below that, the next question must contain one.

Because of the 35% early stop, the template is usually shallower than the target depth; deep trees are rare.

### 4.2 Bind the template to the data (`Expr.instantiate_typed_tree`)

Binding fills each slot with a concrete atom, under rules that keep the arithmetic meaningful:

| Operator | Binding rule |
|---|---|
| `sum`, `diff`, `ratio` | both sides use the same company and the same year |
| `mul` | an amount and a rate for the same company and year (e.g. pretax income × tax rate) |
| `growth` | one concept for one company, two different years; the later year is on top, the earlier is the base |
| `min`, `max`, `avg` | one concept for one company over a random run of at least 2 consecutive years; `avg` becomes `sum(...) ÷ n` |
| named concept | expanded into its formula for one company-year; the expansion is kept wrapped under its name |

Concrete company, year and concept are chosen at random where the rules leave them open. So every question is about
**one company**. If the data does not allow a choice (for example the cell is blank in the real data), binding fails
and the sample is redrawn.

### 4.3 Semantic check (`core/semantic_analyzer.py`)

`SemanticAnalyzer.analyze` walks the bound tree bottom-up and gives every node a **meaning**: what the value is ("gross
profit for Target Corp in 2022", "growth rate of capex from 2021 to 2023", "average inventories across 2022–2024").
This is also where nonsense is rejected: adding amounts of different companies, dividing a rate by an amount, taking a
growth rate of two different quantities, and so on raise a `SemanticError`, and the sample is redrawn.

The analyzer also recognises familiar shapes and names them: a `sum` of all four current-asset components becomes
"total current assets"; `sum` of one concept over consecutive years divided by their count becomes "average …";
nested `min`/`max` over consecutive years become "the minimum/maximum of … using values from Y1 through Y2".

### 4.4 Evaluate (`core/evaluator.py`)

`Evaluator.eval` computes the answer recursively from the atom values: `sum` +, `diff` −, `ratio` ÷, `mul` ×,
`growth` (new − old) ÷ old, `min`, `max`, `pow`. A named concept is evaluated through its formula. Division by zero
rejects the sample. The answer is exact; models are scored correct within 1% of it.

### 4.5 Render the question (`core/question_renderer.py`)

`QuestionRenderer.render` turns the root meaning into English. It builds a phrase from the meanings ("difference
between current liabilities and difference between gross profit and inventories for Target Corp in 2022") and drops it
into one of 22 templates, 13 questions ("What is the value of the …", "Could you give the …") and 9 instructions
("Compute the …", "State the …"). Ending punctuation (none, `?`/`.`, or with a space before it) and the case of the
first letter are random on purpose, so models cannot rely on clean formatting. Shared company and year are stated once
at the end of the phrase when both sides have them.

Random questions do **not** carry an answer-format hint. In particular, growth questions do not say "answer as a
decimal", so a model may answer 34.8 for a growth of 0.348; this is a known limitation (§10).

### 4.6 A worked example (real data, question 67)

```
draws         target depth 5, named-concept probability 0.504
template      diff( <amount>, diff( gross_profit, <amount> ) )       early stop: template depth 2
bound         diff( 44_current_liabilities, diff( gross_profit, 44_inventories ) )
              gross_profit expands to diff( 44_revenue, 44_cost_of_goods_sold ): bound depth 3
              row 44 = Target Corp, 2022 (all slots share company and year: diff rule)
meaning       difference between current liabilities and (difference between gross profit and inventories),
              Target Corp, 2022
answer        21,747 − ((106,005 − 74,963) − 13,902) = 4,607
question      "may you calculate the difference between current liabilities and difference between gross profit
              and inventories for Target Corp in 2022"
multi-turn    1. May you calculate the gross profit for Target Corp in 2022?                          31,042
              2. You should give the difference between gross profit and inventories for Target Corp in 2022 .  17,140
              3. (the original question)                                                             4,607
```

The question row also records `pattern = diff` (the root operator) and `style = random`.

---

## 5. Stage 2, mode 2: financial-metric questions (`--mode metrics`)

Metrics mode asks about real financial ratios such as net margin, ROE or days inventory outstanding. It tests whether a
model **knows the financial definitions**, and, with the expanded style as a control, whether it can apply them.

### 5.1 The metric catalogue (`configs/financial_metrics.json`)

39 metrics, each with a label, a formula over columns and other metrics, an answer unit, a difficulty tier and
optionally a convention note. Formulas are ordinary Python expressions; `name[-1]` means the previous year's value.

| Tier | Count | Examples |
|---|---|---|
| 1 – one-step totals | 9 | gross profit, net income, working capital, book value of equity |
| 2 – single ratios | 15 | current ratio, net margin, asset turnover, EPS, payout ratio, P/E |
| 3 – averages and year-over-year | 7 | ROA and ROE on average balances, inventory turnover, change in working capital |
| 4 – multi-step | 6 | operating margin, NOPAT, DIO, DSO, incremental operating margin |
| 5 – compound | 2 | DuPont ROE, sustainable growth rate |

Examples:

```
net_margin  = net_income / revenue                                  unit percent
roe         = net_income / ((total_equity + total_equity[-1]) / 2)  convention: average equity = mean of this
                                                                     and the previous year-end
nopat       = operating_income * (1 - income_tax)                   convention: use the spreadsheet's tax rate
dupont_roe  = net_margin * asset_turnover * equity_multiplier       convention: use year-end balances
```

A **convention** is added where textbooks disagree on the definition (average or year-end balances, 365-day year, …).
It states the choice without giving the formula. The tiers follow `configs/economics_question.md`. Plain spreadsheet
amounts (e.g. "revenue in 2023") can be asked too, as tier 1. At start-up every name in every formula is checked against
the columns and the other metrics.

### 5.2 Sampling one question (`core/metrics.py`, `MetricQuestionBuilder.sample`)

1. **Tier first**, evenly, then a metric within it, so the many simple metrics do not crowd out the hard ones.
2. **A pattern**: what to ask about the metric.

| Pattern | Question | Expression |
|---|---|---|
| `value` | What was X's *metric* in Y? | metric(Y) |
| `change` | By how much did … change from Y0 to Y1? | metric(Y1) − metric(Y0) |
| `growth` | By what percentage did … grow from Y0 to Y1? | (metric(Y1) − metric(Y0)) ÷ metric(Y0) |
| `cagr` | What was the compound annual growth rate … from Y0 to Y1? | (metric(Y1) ÷ metric(Y0))^(1/(Y1−Y0)) − 1 |
| `average` | What was X's average … over Y0 through Y1? | mean over the years |
| `maximum` / `minimum` | What was X's highest/lowest yearly … over Y0 through Y1? | max/min over the years |

   Growth and CAGR are only asked for amounts and per-share values (growth of a ratio is not a standard question), and
   need a positive base. A `compare` pattern (difference between two companies) exists but is switched off: the
   benchmark shows the model only one company's data.
3. **A company and a year window**: a random run of at least 2 consecutive years.
4. **Binding**: the formula is parsed and turned into the same expression tree as in random mode. Each metric becomes a
   named node over its formula; each column becomes a leaf pointing to one atom; `name[-1]` binds the previous year. A
   missing cell (blank in the real data, or a previous year before 2020) raises an error and the question is redrawn.
5. **Answer**: the same evaluator as in random mode.

The depth of a metric question comes from its formula, not from a setting: `--depth-min/--depth-max` only filter
(defaults 0 and no limit). In the current real set depths run from 0 to 12.

### 5.3 Named and expanded style

Every metric question is written in two styles with the same answer:

- **named**: only the metric name, plus its convention note. The model has to know how to compute it.
- **expanded**: also lists the definitions, one per metric, down to spreadsheet columns. This is a control: only
  reading and arithmetic remain.

With `--style paired` both are written, as two rows with the same `pair_id`. "Named wrong but expanded right" then
means the model did not know the formula. Example (real data, Caterpillar):

```
named     What was Caterpillar Inc's lowest yearly net operating profit after tax (NOPAT) over the years 2023 through
          2024? Use the income tax rate from the spreadsheet as the tax rate. Answer in millions of USD.

expanded  What was Caterpillar Inc's lowest yearly net operating profit after tax (NOPAT) over the years 2023 through
          2024? Use these definitions: net operating profit after tax (NOPAT) = operating income × (1 − income tax);
          operating income = gross profit − operating expenses; gross profit = revenue − cost of goods sold.
          Answer in millions of USD.

expression min( nopat(2023), nopat(2024) ), each nopat expanded down to columns: depth 4.  Answer 10,202.95
```

Every question ends with a unit hint matching the metric: "Answer in millions of USD", "Answer as a decimal (e.g. 0.12
for 12%)", "Answer in USD per share", "Answer in days", or nothing for multiples.

---

## 6. Multi-turn version (both modes)

Next to every question file, stage 2 writes `<output>_multiturn.json`: the same questions as conversations. Each
intermediate value becomes one user turn, bottom-up, each with its own ground truth, and the conversation ends with the
original question. The benchmark sends the turns one at a time, keeping the earlier questions and answers in the
conversation, and scores every turn.

**Metrics mode.** While a question is bound, every metric value (and spreadsheet value) bound along the way is recorded
as a step, in the order they are computed. Each distinct (metric, company, year) becomes one turn: "What was
Caterpillar Inc's gross profit in 2023?", then operating income 2023, NOPAT 2023, the same three for 2024, and finally
the original question (7 turns). Named-style turns carry only the metric name (and convention); expanded-style turns
give the one-level formula ("Use operating income = gross profit − operating expenses"), since its parts were asked in
earlier turns. For a `value` question the last step already is the asked value, so it is asked once, in the original
wording.

**Random mode.** The tree is solved bottom-up: every operator node is one turn, rendered with the same templates as the
full question, and a named concept is one turn ("gross profit for Target Corp in 2022"), not opened up, because the
question itself only names it. Repeated sub-expressions are asked once. A question that is a single operation has a
single turn; with depth up to 7, about 40% of random questions have one turn and the rest 2–9 (up to about 19 on
synthetic data).

**Options.** `--turns leaves` also adds a turn for every spreadsheet value read (long: 40+ turns for deep metric
questions). In the benchmark, `--gold-history` puts the correct answer of each turn into the conversation instead of the
model's own, so an early mistake does not carry forward.

A record looks like this:

```json
{
  "question_id": 67, "original_question": "...", "answer": 4607.0, "depth": 3, "num_turns": 3,
  "messages": [{"role": "user", "content": "May you calculate the gross profit for Target Corp in 2022?"}, ...],
  "turns": [{"turn_number": 1, "op": "gross_profit", "question": "...", "ground_truth": 31042.0, "is_final": false}, ...],
  "style": "random", "pattern": "diff", "pair_id": 67
}
```

---

## 7. Counterfactual reference answers

When stage 2 runs on the counterfactual sheet with `--reference-csv` pointing at the real sheet, it first checks that
both sheets have the same companies and years in the same rows. Every question is then evaluated twice:

- `answer`: on the counterfactual numbers, the sheet the model sees;
- `reference_answer`: the same expression on the real numbers (multi-turn turns get `reference_ground_truth`).

A model that answers `reference_answer` instead of `answer` used remembered real figures instead of reading the sheet.
The benchmark marks such answers (`matches_reference`). For some questions, mostly growth rates, the two answers happen
to be close; those cannot tell memory from reading.

Since real and counterfactual are generated with the same seed and identical layouts, the same seed gives the same
questions on both, with different numbers: the two sets pair up one-to-one.

---

## 8. Output files

For each dataset `<ds>` in `output/<ds>/`:

| File | Contents |
|---|---|
| `<ds>_company_data.csv` | the spreadsheet (stage 1), read by stage 2 |
| `<ds>_company_data.json` | the same rows without blank cells: the data the benchmark shows the model |
| `<ds>_questions.csv` / `.json` | metric questions, 45 named + 45 expanded pairs |
| `<ds>_questions_multiturn.json` | their multi-turn version |
| `<ds>_random_questions.csv` / `.json` | random-tree questions, 90 |
| `<ds>_random_questions_multiturn.json` | their multi-turn version |

Columns of a question row:

| Column | Meaning |
|---|---|
| `question_id`, `question`, `answer` | the question and its exact answer |
| `expression`, `expression_json` | the bound tree, as text and as JSON |
| `template_expression` | the template before binding (random mode) |
| `depth`, `bound_expression_depth` | depth of the bound tree, named concepts counted expanded |
| `template_depth_requested`, `template_actual_depth` | the drawn target depth and the depth the template reached |
| `template_internal_nodes`, `template_leaf_slots`, `bound_leaf_count` | size of the tree |
| `tree_seed`, `binding_seed`, `master_seed`, `derived_prob` | everything needed to rebuild this one question |
| `metric`, `pattern`, `style`, `tier`, `pair_id`, `reference_answer` | question metadata, carried into benchmark results |
| `leaf_<j>_key/concept/label/entity/period/unit/value` | every spreadsheet value the answer uses |

---

## 9. Reproducibility

One `--seed` (the master seed) drives the whole run. For every question it draws a tree seed and a binding seed, and
each step runs under its own seed, so a question can be rebuilt from its row alone, and the same seed and spreadsheet
always give the same file. The benchmark sets were built with seed 42:

```bash
cd script/generator-pipeline
# metric questions (counterfactual adds --reference-csv ../../output/real/real_company_data.csv)
python 2-generate-questions.py --mode metrics --style paired --n 45 --seed 42 \
    --csv ../../output/real/real_company_data.csv --output ../../output/real/real_questions.csv
# random-tree questions
python 2-generate-questions.py --mode random --n 90 --seed 42 \
    --csv ../../output/real/real_company_data.csv --output ../../output/real/real_random_questions.csv
```

The full set of commands is in the readme. `run.sh --real` and `run.sh --counterfactual` download the SEC data again
before generating; the filings change over time, so use the scripts directly on the existing data to keep the
benchmark stable.

---

## 10. Known limitations

- **Single-company questions only.** The benchmark shows the model one company's data, so questions comparing two
  companies are switched off in metrics mode, and random trees are bound to one company.
- **Random questions have no brackets.** "difference between A and sum of B scaled by C and D" can be read more than
  one way once trees get deep; this is why random mode stops at depth 7.
- **Random growth questions have no answer-format hint**, so percent vs decimal answers (×100) count as wrong.
- **Random multi-turn chains are short** (about 40% single-turn), much shorter than metric chains (up to 55 turns).
- **Real data has gaps.** Cells a company does not report stay blank and are never asked about; `stock_price` and
  `employees` are always blank, so price-based metrics (P/E, P/B, dividend yield, market cap) only appear on synthetic
  data. `current_assets` is the sum of four columns and is lower than the reported figure.
- **Memorisation.** Real companies' figures may be in a model's training data; the counterfactual set exists to measure
  that.

---

## 11. Where to change things

| To … | Change |
|---|---|
| add a financial metric | a line in `configs/financial_metrics.json` (formula over columns and other metrics, `name[-1]` for last year) |
| add a named concept to random trees | `DERIVED_CONCEPTS` in `core/tree.py` |
| add a real company | its CIK in `configs/real_companies.json` |
| change how synthetic numbers are generated | `generate_company_row_for_given_year` in `1-generate-data.py` |
| change question wording | `QUESTION_TEMPLATES` and `expr_phrase` in `core/question_renderer.py` (random); `sample` and `step_question` in `core/metrics.py` (metrics) |
| allow or forbid an operator combination | the `analyze_*` methods in `core/semantic_analyzer.py` |
| change the question patterns | `PATTERNS` in `core/metrics.py` |
