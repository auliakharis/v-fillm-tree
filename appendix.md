# Appendix: benchmark examples

Examples taken from the benchmark files and from the stored results of gemma-4-12B (QAT w4a16, local vLLM), so the prompts are exactly what the model received. Company data blocks are shortened to a pointer where they repeat section 5. All amounts are in millions of USD; `income_tax` is a rate.

## 1. Random-tree and metric question at the same depth (depth 4)

Depth = depth of the expression tree once named metrics are written out down to spreadsheet columns.

**Metric question** (`output/real/real_questions.json`, named style):

> What was Caterpillar Inc's lowest yearly net operating profit after tax (NOPAT) over the years 2023 through 2024? Use the income tax rate from the spreadsheet as the tax rate. Answer in millions of USD.

- Expression: `min(nopat, nopat)` (each `nopat` = operating income × (1 − income tax), operating income = gross profit − operating expenses, gross profit = revenue − cost of goods sold)
- Answer: 10,202.9454

**Random-tree question** (`output/real/real_random_questions.json`):

> what is the value of the maximum of operating expenses for Caterpillar Inc using values from 2021 through 2025 ?

- Expression: `max(max(max(max(25_operating_expenses, 26_operating_expenses), 27_operating_expenses), 28_operating_expenses), 29_operating_expenses)`
- Answer: 11,686

The metric question names one financial concept and leaves the formula to the model; the random-tree question spells out every operation but has no financial meaning, and its wording comes from templates (random casing and spacing are deliberate).

## 2. Prompt, named style (single-turn)

Only the metric name and a convention note: the model must know how NOPAT is computed. Sent as one user message.

```
ROLE: Financial analyst. Answer using ONLY the data below. No commentary.

=== DATA ===
[Caterpillar Inc's data for 2020-2025, shown in full in section 5]
=== END ===

QUESTION: What was Caterpillar Inc's lowest yearly net operating profit after tax (NOPAT) over the years 2023 through 2024? Use the income tax rate from the spreadsheet as the tax rate. Answer in millions of USD.

RULES:
- Extract only the numbers you need.
- Show calculations in 1–3 lines max if needed.
- Last line MUST be: Answer: <value>
- <value> is either a number, True, or False. Nothing else.
- Do NOT explain, summarize, or add anything after the Answer line.

- Do NOT show your thinking process.

SOLVE NOW:
```

Model reply (wrong; ground truth 10,202.9454):

```
2023 NOPAT: (67060 - 42767 - 11327 - (-84)) * (1 - 0.2131) = 13170 * 0.7869 = 10365.25
2024 NOPAT: (64809 - 40199 - 11538 - (-301)) * (1 - 0.1966) = 13373 * 0.8034 = 10743.13
Lowest: 10365.25

Answer: 10365.25
```

Why it is wrong: the model also subtracted `non_operating_expenses` from operating income, which the benchmark's
definition does not (operating income = gross profit − operating expenses). The arithmetic is fine; the formula is not.

## 3. Prompt, expanded style (single-turn)

The same question with the definitions written out down to spreadsheet columns. Sent as one user message.

```
ROLE: Financial analyst. Answer using ONLY the data below. No commentary.

=== DATA ===
[Caterpillar Inc's data for 2020-2025, shown in full in section 5]
=== END ===

QUESTION: What was Caterpillar Inc's lowest yearly net operating profit after tax (NOPAT) over the years 2023 through 2024? Use these definitions: net operating profit after tax (NOPAT) = operating income × (1 − income tax); operating income = gross profit − operating expenses; gross profit = revenue − cost of goods sold. Answer in millions of USD.

RULES:
- Extract only the numbers you need.
- Show calculations in 1–3 lines max if needed.
- Last line MUST be: Answer: <value>
- <value> is either a number, True, or False. Nothing else.
- Do NOT explain, summarize, or add anything after the Answer line.

- Do NOT show your thinking process.

SOLVE NOW:
```

Model reply (correct; ground truth 10,202.9454):

```
2023: Gross Profit = 67060.0 - 42767.0 = 24293.0; Operating Income = 24293.0 - 11327.0 = 12966.0; NOPAT = 12966.0 * (1 - 0.2131) = 10201.0594
2024: Gross Profit = 64809.0 - 40199.0 = 24610.0; Operating Income = 24610.0 - 11538.0 = 13072.0; NOPAT = 13072.0 * (1 - 0.1966) = 10522.2128
Lowest NOPAT is 10201.0594

Answer: 10201.0594
```

## 4. Multi-turn (named style, same question)

The data and rules go in a system message once; then one user turn per intermediate value, ending with the original question. Each request carries the whole conversation so far, with the model's own earlier answers (reasoning tags removed).

**System message:**

```
You are a financial analyst. Answer using ONLY the data below. No commentary.

=== DATA ===
[Caterpillar Inc's data for 2020-2025, shown in full in section 5]
=== END ===

RULES:
- Extract only the numbers you need.
- Show calculations in 1-3 lines max if needed.
- Last line MUST be: Answer: <value>
- <value> is either a number, True, or False. Nothing else.
- Do NOT explain or add anything after the Answer line.
- Do NOT show your thinking process.
```

**Turns** (7 turns; final answer correct):

**Turn 1** (gross_profit) - user:

> What was Caterpillar Inc's gross profit in 2023? Answer in millions of USD.

Assistant (correct; ground truth 24,293):

```
Year 2023:
revenue: 67060.0
cost_of_goods_sold: 42767.0

Gross Profit = 67060.0 - 42767.0 = 24293.0

Answer: 24293.0
```

**Turn 2** (operating_income) - user:

> What was Caterpillar Inc's operating income in 2023? Answer in millions of USD.

Assistant (correct; ground truth 12,966):

```
Year 2023:
revenue: 67060.0
cost_of_goods_sold: 42767.0
operating_expenses: 11327.0

Operating Income = (67060.0 - 42767.0) - 11327.0 = 12966.0

Answer: 12966.0
```

**Turn 3** (nopat) - user:

> What was Caterpillar Inc's net operating profit after tax (NOPAT) in 2023? Use the income tax rate from the spreadsheet as the tax rate. Answer in millions of USD.

Assistant (correct; ground truth 10,202.9454):

```
Year 2023:
Operating Income = 12966.0
Income Tax Rate = 0.2131

NOPAT = Operating Income * (1 - Income Tax Rate)
NOPAT = 12966.0 * (1 - 0.2131) = 10200.2282

Answer: 10200.2282
```

**Turn 4** (gross_profit) - user:

> What was Caterpillar Inc's gross profit in 2024? Answer in millions of USD.

Assistant (correct; ground truth 24,610):

```
Year 2024:
revenue: 64809.0
cost_of_goods_sold: 40199.0

Gross Profit = 64809.0 - 40199.0 = 24610.0

Answer: 24610.0
```

**Turn 5** (operating_income) - user:

> What was Caterpillar Inc's operating income in 2024? Answer in millions of USD.

Assistant (correct; ground truth 13,072):

```
Year 2024:
revenue: 64809.0
cost_of_goods_sold: 40199.0
operating_expenses: 11538.0

Operating Income = (64809.0 - 40199.0) - 11538.0 = 13072.0

Answer: 13072.0
```

**Turn 6** (nopat) - user:

> What was Caterpillar Inc's net operating profit after tax (NOPAT) in 2024? Use the income tax rate from the spreadsheet as the tax rate. Answer in millions of USD.

Assistant (correct; ground truth 10,502.0448):

```
Year 2024:
Operating Income = 13072.0
Income Tax Rate = 0.1966

NOPAT = 13072.0 * (1 - 0.1966) = 10524.4608

Answer: 10524.4608
```

**Turn 7** (minimum) - user:

> What was Caterpillar Inc's lowest yearly net operating profit after tax (NOPAT) over the years 2023 through 2024? Use the income tax rate from the spreadsheet as the tax rate. Answer in millions of USD.

Assistant (correct; ground truth 10,202.9454):

```
Year 2023:
Operating Income = 12966.0
Tax Rate = 0.2131
NOPAT = 12966.0 * (1 - 0.2131) = 10200.2282

Year 2024:
Operating Income = 13072.0
Tax Rate = 0.1966
NOPAT = 13072.0 * (1 - 0.1966) = 10524.4608

Lowest NOPAT = 10200.2282

Answer: 10200.2282
```

## 5. Company sheet, real data (Caterpillar Inc)

As given to the model inside `=== DATA ===`: the asked-about company's rows only, one block per year. Source: SEC EDGAR 10-K filings (`output/real/real_company_data.json`).

```
Company: Caterpillar Inc
  Year 2020:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 41748.0 (millions of USD)
    cost_of_goods_sold: 29082.0 (millions of USD)
    operating_expenses: 8113.0 (millions of USD)
    non_operating_expenses: 558.0 (millions of USD)
    income_tax: 0.2518 (ratio)
    total_assets: 78324.0 (millions of USD)
    total_liabilities: 62946.0 (millions of USD)
    total_equity: 15378.0 (millions of USD)
    cash: 9352.0 (millions of USD)
    accounts_receivable: 7317.0 (millions of USD)
    inventories: 11402.0 (millions of USD)
    current_liabilities: 25717.0 (millions of USD)
    capex: 978.0 (millions of USD)
    dividends_paid: 2243.0 (millions of USD)
    shares_outstanding: 545.3 (millions of shares)
  Year 2021:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 50971.0 (millions of USD)
    cost_of_goods_sold: 35513.0 (millions of USD)
    operating_expenses: 8580.0 (millions of USD)
    non_operating_expenses: -1326.0 (millions of USD)
    income_tax: 0.2123 (ratio)
    total_assets: 82793.0 (millions of USD)
    total_liabilities: 66277.0 (millions of USD)
    total_equity: 16516.0 (millions of USD)
    cash: 9254.0 (millions of USD)
    accounts_receivable: 8477.0 (millions of USD)
    inventories: 14038.0 (millions of USD)
    current_liabilities: 29847.0 (millions of USD)
    capex: 1093.0 (millions of USD)
    dividends_paid: 2332.0 (millions of USD)
    shares_outstanding: 535.9 (millions of shares)
  Year 2022:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 59427.0 (millions of USD)
    cost_of_goods_sold: 41350.0 (millions of USD)
    operating_expenses: 10173.0 (millions of USD)
    non_operating_expenses: -848.0 (millions of USD)
    income_tax: 0.2362 (ratio)
    total_assets: 81943.0 (millions of USD)
    total_liabilities: 66052.0 (millions of USD)
    total_equity: 15891.0 (millions of USD)
    cash: 7004.0 (millions of USD)
    accounts_receivable: 8856.0 (millions of USD)
    inventories: 16270.0 (millions of USD)
    current_liabilities: 31531.0 (millions of USD)
    capex: 1296.0 (millions of USD)
    dividends_paid: 2440.0 (millions of USD)
    shares_outstanding: 516.3 (millions of shares)
  Year 2023:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 67060.0 (millions of USD)
    cost_of_goods_sold: 42767.0 (millions of USD)
    operating_expenses: 11327.0 (millions of USD)
    non_operating_expenses: -84.0 (millions of USD)
    income_tax: 0.2131 (ratio)
    total_assets: 87476.0 (millions of USD)
    total_liabilities: 67973.0 (millions of USD)
    total_equity: 19503.0 (millions of USD)
    cash: 6978.0 (millions of USD)
    accounts_receivable: 9310.0 (millions of USD)
    inventories: 16565.0 (millions of USD)
    current_liabilities: 34728.0 (millions of USD)
    capex: 1597.0 (millions of USD)
    dividends_paid: 2563.0 (millions of USD)
    shares_outstanding: 499.4 (millions of shares)
  Year 2024:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 64809.0 (millions of USD)
    cost_of_goods_sold: 40199.0 (millions of USD)
    operating_expenses: 11538.0 (millions of USD)
    non_operating_expenses: -301.0 (millions of USD)
    income_tax: 0.1966 (ratio)
    total_assets: 87764.0 (millions of USD)
    total_liabilities: 68270.0 (millions of USD)
    total_equity: 19494.0 (millions of USD)
    cash: 6889.0 (millions of USD)
    accounts_receivable: 9282.0 (millions of USD)
    inventories: 16827.0 (millions of USD)
    current_liabilities: 32272.0 (millions of USD)
    capex: 1988.0 (millions of USD)
    dividends_paid: 2646.0 (millions of USD)
    shares_outstanding: 477.9 (millions of shares)
  Year 2025:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 67589.0 (millions of USD)
    cost_of_goods_sold: 44752.0 (millions of USD)
    operating_expenses: 11686.0 (millions of USD)
    non_operating_expenses: -390.0 (millions of USD)
    income_tax: 0.2398 (ratio)
    total_assets: 98585.0 (millions of USD)
    total_liabilities: 77267.0 (millions of USD)
    total_equity: 21318.0 (millions of USD)
    cash: 9980.0 (millions of USD)
    accounts_receivable: 10920.0 (millions of USD)
    inventories: 18135.0 (millions of USD)
    current_liabilities: 36558.0 (millions of USD)
    capex: 2821.0 (millions of USD)
    dividends_paid: 2749.0 (millions of USD)
    shares_outstanding: 465.3 (millions of shares)
```

## 6. Company sheet, counterfactual data (Caterpillar Inc)

The same company and years with every number moved by a random 10-30% (own factor per cell), so the answer differs from the real filings and cannot be recalled from memory (`output/counterfactual/counterfactual_company_data.json`).

```
Company: Caterpillar Inc
  Year 2020:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 51792.5 (millions of USD)
    cost_of_goods_sold: 25759.8 (millions of USD)
    operating_expenses: 5802.6 (millions of USD)
    non_operating_expenses: 454.8 (millions of USD)
    income_tax: 0.3096 (ratio)
    total_assets: 57542.6 (millions of USD)
    total_liabilities: 69991.4 (millions of USD)
    total_equity: 18745.9 (millions of USD)
    cash: 11108.6 (millions of USD)
    accounts_receivable: 9056.5 (millions of USD)
    inventories: 14691.9 (millions of USD)
    current_liabilities: 20893.7 (millions of USD)
    capex: 1249.8 (millions of USD)
    dividends_paid: 1747.9 (millions of USD)
    shares_outstanding: 480.8 (millions of shares)
  Year 2021:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 66257.9 (millions of USD)
    cost_of_goods_sold: 27868.8 (millions of USD)
    operating_expenses: 10245.4 (millions of USD)
    non_operating_expenses: -950.5 (millions of USD)
    income_tax: 0.2759 (ratio)
    total_assets: 101583.4 (millions of USD)
    total_liabilities: 85749.9 (millions of USD)
    total_equity: 19317.0 (millions of USD)
    cash: 7734.4 (millions of USD)
    accounts_receivable: 10778.9 (millions of USD)
    inventories: 16597.5 (millions of USD)
    current_liabilities: 34552.2 (millions of USD)
    capex: 805.9 (millions of USD)
    dividends_paid: 2777.3 (millions of USD)
    shares_outstanding: 455.3 (millions of shares)
  Year 2022:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 76900.7 (millions of USD)
    cost_of_goods_sold: 30062.2 (millions of USD)
    operating_expenses: 12528.4 (millions of USD)
    non_operating_expenses: -693.1 (millions of USD)
    income_tax: 0.2843 (ratio)
    total_assets: 63499.1 (millions of USD)
    total_liabilities: 56757.7 (millions of USD)
    total_equity: 20428.4 (millions of USD)
    cash: 8938.3 (millions of USD)
    accounts_receivable: 7755.3 (millions of USD)
    inventories: 20206.6 (millions of USD)
    current_liabilities: 38157.8 (millions of USD)
    capex: 1142.2 (millions of USD)
    dividends_paid: 1970.8 (millions of USD)
    shares_outstanding: 397.8 (millions of shares)
  Year 2023:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 80450.2 (millions of USD)
    cost_of_goods_sold: 51396.3 (millions of USD)
    operating_expenses: 13401.0 (millions of USD)
    non_operating_expenses: -59.1 (millions of USD)
    income_tax: 0.1723 (ratio)
    total_assets: 72017.5 (millions of USD)
    total_liabilities: 86516.4 (millions of USD)
    total_equity: 24467.2 (millions of USD)
    cash: 8150.1 (millions of USD)
    accounts_receivable: 11768.9 (millions of USD)
    inventories: 20626.9 (millions of USD)
    current_liabilities: 44210.6 (millions of USD)
    capex: 1928.7 (millions of USD)
    dividends_paid: 2989.7 (millions of USD)
    shares_outstanding: 594.8 (millions of shares)
  Year 2024:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 47056.5 (millions of USD)
    cost_of_goods_sold: 31582.0 (millions of USD)
    operating_expenses: 14667.1 (millions of USD)
    non_operating_expenses: -333.7 (millions of USD)
    income_tax: 0.244 (ratio)
    total_assets: 72210.8 (millions of USD)
    total_liabilities: 54679.8 (millions of USD)
    total_equity: 21935.6 (millions of USD)
    cash: 8776.2 (millions of USD)
    accounts_receivable: 10395.3 (millions of USD)
    inventories: 15092.6 (millions of USD)
    current_liabilities: 26398.6 (millions of USD)
    capex: 2216.6 (millions of USD)
    dividends_paid: 3089.8 (millions of USD)
    shares_outstanding: 587.8 (millions of shares)
  Year 2025:
    ticker: CAT
    sector: Industrials
    country: USA
    exchange: NYSE
    revenue: 85869.7 (millions of USD)
    cost_of_goods_sold: 57767.1 (millions of USD)
    operating_expenses: 8478.5 (millions of USD)
    non_operating_expenses: -302.8 (millions of USD)
    income_tax: 0.2941 (ratio)
    total_assets: 69060.3 (millions of USD)
    total_liabilities: 62834.0 (millions of USD)
    total_equity: 15944.3 (millions of USD)
    cash: 11863.6 (millions of USD)
    accounts_receivable: 7854.9 (millions of USD)
    inventories: 15145.0 (millions of USD)
    current_liabilities: 42358.8 (millions of USD)
    capex: 2295.9 (millions of USD)
    dividends_paid: 2182.1 (millions of USD)
    shares_outstanding: 403.0 (millions of shares)
```

## 7. Company sheet, synthetic data (Orion Financial Group)

A generated company (`output/synthetic/synthetic_company_data.json`, from `1-generate-data.py`).

```
Company: Orion Financial Group
  Year 2020:
    ticker: ORFG
    sector: Financials
    country: UK
    exchange: LSE
    credit_rating: BBB
    revenue: 87989 (millions of USD)
    cost_of_goods_sold: 47755 (millions of USD)
    operating_expenses: 21496 (millions of USD)
    non_operating_expenses: 13741 (millions of USD)
    income_tax: 0.2826973948963394 (ratio)
    total_assets: 67863 (millions of USD)
    total_liabilities: 33826 (millions of USD)
    total_equity: 34037 (millions of USD)
    cash: 14348 (millions of USD)
    accounts_receivable: 7759 (millions of USD)
    inventories: 5962 (millions of USD)
    short_term_investments: 7772 (millions of USD)
    current_liabilities: 11321 (millions of USD)
    capex: 8538 (millions of USD)
    dividends_paid: 165 (millions of USD)
    shares_outstanding: 2197 (millions of shares)
    stock_price: 773.7 (USD)
    employees: 430770 (count)
  Year 2021:
    ticker: ORFG
    sector: Financials
    country: UK
    exchange: LSE
    credit_rating: BBB
    revenue: 98792 (millions of USD)
    cost_of_goods_sold: 73202 (millions of USD)
    operating_expenses: 24051 (millions of USD)
    non_operating_expenses: 20837 (millions of USD)
    income_tax: 0.17315500988111326 (ratio)
    total_assets: 79108 (millions of USD)
    total_liabilities: 19965 (millions of USD)
    total_equity: 59143 (millions of USD)
    cash: 11712 (millions of USD)
    accounts_receivable: 8445 (millions of USD)
    inventories: 7867 (millions of USD)
    short_term_investments: 8237 (millions of USD)
    current_liabilities: 7909 (millions of USD)
    capex: 9407 (millions of USD)
    dividends_paid: 0 (millions of USD)
    shares_outstanding: 1714 (millions of shares)
    stock_price: 198.55 (USD)
    employees: 17387 (count)
  Year 2022:
    ticker: ORFG
    sector: Financials
    country: UK
    exchange: LSE
    credit_rating: BBB
    revenue: 115348 (millions of USD)
    cost_of_goods_sold: 63745 (millions of USD)
    operating_expenses: 26882 (millions of USD)
    non_operating_expenses: 10874 (millions of USD)
    income_tax: 0.1126434082320391 (ratio)
    total_assets: 89512 (millions of USD)
    total_liabilities: 65676 (millions of USD)
    total_equity: 23836 (millions of USD)
    cash: 8636 (millions of USD)
    accounts_receivable: 9324 (millions of USD)
    inventories: 2433 (millions of USD)
    short_term_investments: 12753 (millions of USD)
    current_liabilities: 21416 (millions of USD)
    capex: 3204 (millions of USD)
    dividends_paid: 2421 (millions of USD)
    shares_outstanding: 13320 (millions of shares)
    stock_price: 121.5 (USD)
    employees: 229554 (count)
  Year 2023:
    ticker: ORFG
    sector: Financials
    country: UK
    exchange: LSE
    credit_rating: BBB
    revenue: 127775 (millions of USD)
    cost_of_goods_sold: 81062 (millions of USD)
    operating_expenses: 30563 (millions of USD)
    non_operating_expenses: 17100 (millions of USD)
    income_tax: 0.24845380295306316 (ratio)
    total_assets: 263222 (millions of USD)
    total_liabilities: 154461 (millions of USD)
    total_equity: 108761 (millions of USD)
    cash: 13631 (millions of USD)
    accounts_receivable: 11364 (millions of USD)
    inventories: 5922 (millions of USD)
    short_term_investments: 37697 (millions of USD)
    current_liabilities: 39879 (millions of USD)
    capex: 7088 (millions of USD)
    dividends_paid: 0 (millions of USD)
    shares_outstanding: 14263 (millions of shares)
    stock_price: 686.53 (USD)
    employees: 54181 (count)
  Year 2024:
    ticker: ORFG
    sector: Financials
    country: UK
    exchange: LSE
    credit_rating: BBB
    revenue: 142085 (millions of USD)
    cost_of_goods_sold: 77438 (millions of USD)
    operating_expenses: 34892 (millions of USD)
    non_operating_expenses: 17297 (millions of USD)
    income_tax: 0.1796279285488746 (ratio)
    total_assets: 269218 (millions of USD)
    total_liabilities: 104036 (millions of USD)
    total_equity: 165182 (millions of USD)
    cash: 58304 (millions of USD)
    accounts_receivable: 12144 (millions of USD)
    inventories: 8221 (millions of USD)
    short_term_investments: 26878 (millions of USD)
    current_liabilities: 41540 (millions of USD)
    capex: 11785 (millions of USD)
    dividends_paid: 87 (millions of USD)
    shares_outstanding: 3729 (millions of shares)
    stock_price: 113.85 (USD)
    employees: 284466 (count)
  Year 2025:
    ticker: ORFG
    sector: Financials
    country: UK
    exchange: LSE
    credit_rating: BBB
    revenue: 133448 (millions of USD)
    cost_of_goods_sold: 85983 (millions of USD)
    operating_expenses: 12201 (millions of USD)
    non_operating_expenses: 12436 (millions of USD)
    income_tax: 0.27393908535390893 (ratio)
    total_assets: 192213 (millions of USD)
    total_liabilities: 79040 (millions of USD)
    total_equity: 113173 (millions of USD)
    cash: 43847 (millions of USD)
    accounts_receivable: 5376 (millions of USD)
    inventories: 11315 (millions of USD)
    short_term_investments: 5816 (millions of USD)
    current_liabilities: 22329 (millions of USD)
    capex: 4532 (millions of USD)
    dividends_paid: 1662 (millions of USD)
    shares_outstanding: 9950 (millions of shares)
    stock_price: 35.24 (USD)
    employees: 12356 (count)
```
