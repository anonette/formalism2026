#!/usr/bin/env python3
"""Add date_filed from CourtListener cluster API to existing dataset."""
from cluster_enrichment import enrich_clusters
from pathlib import Path
import json
import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
token = os.getenv('CL_TOKEN')

# Load opinions
opinions = [json.loads(f.read_text(encoding='utf-8')) for f in Path('data/raw_opinions').glob('*.json')]
print(f'Enriching {len(opinions)} opinions...')

# Enrich
results = enrich_clusters(opinions, Path('data/formalism/cache'), cl_token=token)

# Load dataset
df = pd.read_parquet('data/formalism/datasets/formalism_scores.parquet')

# Map cluster_id to date_filed
cluster_dates = {cid: data['date_filed'] for cid, data in results.items()}
df['date_filed'] = df['cluster_id'].map(cluster_dates)

# Save
df.to_parquet('data/formalism/datasets/formalism_scores.parquet')
df.to_csv('data/formalism/datasets/formalism_scores.csv', index=False)
print(f'Updated dataset with dates')
print(f'Date range: {df["date_filed"].min()} to {df["date_filed"].max()}')
