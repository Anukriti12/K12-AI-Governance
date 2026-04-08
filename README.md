# Characterizing Agency and Authority in AI Governance Frameworks for K-12 Education

## Project Overview

As generative AI proliferates across K-12 schools, no federal regulations govern its use. 
32 states have issued official AI guidance documents as of early 2026, creating a fragmented 
governance landscape. This project uses computational and qualitative methods to analyze 
these documents systematically.

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure paths
cp config.py.example config.py   # edit paths as needed

# 3. Collect data
python src/extraction/fetch_guidelines.py
python src/extraction/extract_text.py
python src/extraction/extract_citations.py
python src/extraction/classify_citations.py

# 4. Run diffusion analysis
python src/diffusion/preprocess.py
python src/diffusion/similarity.py
python src/diffusion/network.py

# 5. Run RQ analyses
python src/analysis/rq1_authority.py

# 6. Generate figures
python src/visualization/network_viz.py
python src/visualization/heatmaps.py
python src/visualization/citation_charts.py
```

## Data Sources

- **State AI Guidelines**: Ballotpedia + manual DoE website verification
