"""Generate improvement recommendations based on pipeline results."""
import pandas as pd
import json
from pathlib import Path

def main():
    df = pd.read_parquet('data/formalism/datasets/formalism_scores.parquet')
    
    print("="*70)
    print("IMPROVEMENT RECOMMENDATIONS")
    print("="*70)
    
    # 1. Distribution skew analysis
    print("\n1. DISTRIBUTION SKEW (potential Level 2 threshold issues)")
    print("-"*70)
    vars_list = ['legal_intro','policy_intro','ideological_intro','balancing','statutory_purpose',
                 'principles_invoked','extra_legal_research','discretion_acknowledged',
                 'difficulty_acknowledged','innovation_claim','implementation_concern']
    
    for var in vars_list:
        if var in df.columns:
            counts = df[var].value_counts(dropna=False).sort_index()
            total = len(df) - df[var].isna().sum()
            if total > 0:
                p0 = counts.get(0, 0) / total
                p1 = counts.get(1, 0) / total  
                p2 = counts.get(2, 0) / total
                
                # Flag if Level 2 is very rare
                if p2 < 0.05:
                    print(f"  {var}: p2={p2:.1%} (Level 2 may be too strict)")
                    # Suggest looser criteria for specific variables
                    
    # 2. Missing formalist opinions
    print("\n2. FORMALISM SCORE DISTRIBUTION")
    print("-"*70)
    if 'formalism_overall' in df.columns:
        fscores = df['formalism_overall'].dropna()
        print(f"  Min:    {fscores.min():.3f}")
        print(f"  Max:    {fscores.max():.3f}")
        print(f"  Mean:   {fscores.mean():.3f}")
        print(f"  Median: {fscores.median():.3f}")
        
        n_formalist = (fscores > 0).sum()
        n_anti = (fscores < 0).sum()
        print(f"\n  Formalist (>0):      {n_formalist} ({100*n_formalist/len(fscores):.1f}%)")
        print(f"  Anti-formalist (<0): {n_anti} ({100*n_anti/len(fscores):.1f}%)")
        
        if n_formalist < 0.2 * len(fscores):
            print("\n  NOTE: Very few formalist segments. Consider:")
            print("    - Sampling more originalist/textualist authors")
            print("    - Reviewing if Level 2 thresholds are too strict")
    
    # 3. Tenet coverage issues
    print("\n3. TENET COVERAGE ANALYSIS")
    print("-"*70)
    for col in df.columns:
        if col.endswith('_coverage'):
            mean_cov = df[col].mean()
            if mean_cov < 0.8:
                tenet = col.replace('_coverage', '')
                print(f"  {tenet}: {mean_cov:.1%} coverage")
                
    # 4. Segment type recommendations
    print("\n4. SUGGESTIONS FOR EXPANDED ANALYSIS")
    print("-"*70)
    print("  - Add inter-coder reliability check (human vs LLM)")
    print("  - Compare formalism by Justice (author)")
    print("  - Analyze temporal trends")
    print("  - Run on additional courts (Circuit/State)")
    
if __name__ == '__main__':
    main()
