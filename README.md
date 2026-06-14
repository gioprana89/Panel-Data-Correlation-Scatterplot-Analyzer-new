# STATCAL ONLINE - Panel Data Correlation & Scatterplot Analyzer

This Python Streamlit application analyzes panel data using Pearson or Spearman correlation matrices, publication-ready correlation heatmaps, and flexible scatterplots.

## Main features

- Upload Excel data (`.xlsx` or `.xls`)
- Select worksheet
- Filter data by category variables such as company, source code, sector, or year
- Optional time/date range filter
- Select numeric variables for correlation analysis
- Pearson and Spearman correlation methods
- Adjustable decimal digits
- Publication-style correlation heatmap with multiple scientific color palettes
- Adjustable figure size, label size, cell value size, grid line width, and label rotation
- Scatterplot between two selected numeric variables
- Optional category color grouping
- Optional trendline and point labels
- Optional pairwise scatterplot matrix
- Export heatmap/scatterplot/pairwise scatter matrix to high-resolution PNG
- DPI options: 300, 600, 900, 1200, 1500
- Export correlation matrix, filtered data, numeric data, and metadata to Excel

## How to run

```bash
pip install -r requirements.txt
python -m streamlit run main.py
```

## Sample data

The included sample file is `data_sektor_energi.xlsx`.
