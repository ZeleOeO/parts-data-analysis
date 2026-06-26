# Luminovo Parts Data Analysis

This repository contains tools for analyzing and fixing missing attribute coverage in the `parts_sample.csv` dataset. The analysis evaluates how completely our component data is filled, specifically looking at key attributes: `package`, `mounting`, and `pin_count`.

## Files & Scripts

### Data
* **`parts_sample.csv`**: The raw dataset containing part placements, MPNs (Manufacturer Part Numbers), and component attributes.
* **`coverage_analysis.txt`**: A detailed terminal report showing system coverage, per-field fill rates, and breakdowns by tenant and manufacturer.

### Dashboards
* **`dashboard.html`**: A standalone, interactive visualization of the data found in `coverage_analysis.txt`. Open this file directly in any modern web browser to view the coverage KPIs, fill rates, and stacked bar charts for tenant/manufacturer coverage.

### Python Scripts
* **`coverage_analysis.py`**: Analyzes the dataset and outputs the statistics found in `coverage_analysis.txt`. It breaks down coverage by tenant and manufacturer and identifies description mining potential.
* **`fix.py`**: A propagation script that identifies fully covered components (where all attributes are known) and attempts to backfill missing attributes for the same MPNs across the rest of the dataset. It prints a rich terminal summary of what was successfully recovered.
* **`description_analysis.py`**: Analyzes the `description` column for hints to recover missing attributes.
* **`group_mpns.py`**: Groups similar MPNs and identifies discrepancies.
* **`manufacturer_analysis.py`**: Focuses specifically on manufacturer data quality.
* **`value_analysis.py`**: Analyzes the value column for data quality and consistency.

## Usage

### Viewing the Dashboard
No server is required. Simply double-click `dashboard.html` to open it in Chrome, Firefox, or Safari.

### Running Analysis
Ensure you have Python 3.7+ installed. To run the propagation fix and view the results in the terminal:

```bash
python3 fix.py
```

To run the coverage analysis:

```bash
python3 coverage_analysis.py
```
