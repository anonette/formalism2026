"""Quick results check."""
import pandas as pd

df = pd.read_parquet('data/formalism/datasets/formalism_dataset.parquet')
print('='*60)
print('PIPELINE RESULTS')
print('='*60)
print(f'Segments: {len(df)}')
print(f'Opinions: {df["opinion_id"].nunique()}')
print()

vars_list = ['legal_intro','policy_intro','ideological_intro','balancing','statutory_purpose',
        'principles_invoked','extra_legal_research','first_person_reflection',
        'discretion_acknowledged','difficulty_acknowledged','intervention_issue',
        'authority_to_intervene','innovation_claim','implementation_concern']

print('VARIABLE DISTRIBUTIONS:')
print(f'{"Variable":<28} {"n":<6} {"0":<6} {"1":<6} {"2":<6} {"NULL":<6}')
print('-'*60)

for v in vars_list:
    if v in df.columns:
        valid = df[v].notna().sum()
        null_count = df[v].isna().sum()
        if valid > 0:
            c0 = (df[v] == 0).sum()
            c1 = (df[v] == 1).sum()
            c2 = (df[v] == 2).sum()
            print(f'{v:<28} {valid:<6} {c0:<6} {c1:<6} {c2:<6} {null_count:<6}')
        else:
            print(f'{v:<28} {0:<6} {"-":<6} {"-":<6} {"-":<6} {null_count:<6}')

print()
print('STABILITY:')
if '_all_stable' in df.columns:
    stable = df['_all_stable'].sum()
    total = len(df)
    print(f'  Fully stable segments: {stable}/{total} ({100*stable/total:.1f}%)')
