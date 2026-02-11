"""Analyze variable instability between runs to identify improvement areas."""
import json
from pathlib import Path
from collections import Counter, defaultdict

def analyze_instability():
    llm_raw = Path('data/formalism/llm_raw')
    
    # Group files by segment and block
    # Pattern: {opinion_id}_{segN}_{block}_run{1|2}.json
    segments = defaultdict(lambda: defaultdict(dict))
    
    for f in llm_raw.glob('*.json'):
        parts = f.stem.split('_')
        # e.g., ['11124829', 'seg0', 'institutional', 'block', 'run1']
        opinion_id = parts[0]
        seg_id = parts[1]
        run_part = parts[-1]  # 'run1' or 'run2'
        block = '_'.join(parts[2:-1])  # e.g., 'institutional_block'
        
        segment_key = f"{opinion_id}_{seg_id}"
        with open(f) as fp:
            data = json.load(fp)
        segments[segment_key][block][run_part] = data.get('parsed', {})
    
    # Collect variable stats
    var_stats = defaultdict(lambda: {'agree': 0, 'disagree': 0, 'transitions': Counter()})
    disagreement_examples = defaultdict(list)
    
    for seg_key, blocks in segments.items():
        for block_name, runs in blocks.items():
            if 'run1' not in runs or 'run2' not in runs:
                continue
            
            r1 = runs['run1']
            r2 = runs['run2']
            
            for var in set(r1.keys()) | set(r2.keys()):
                v1 = r1.get(var)
                v2 = r2.get(var)
                
                if v1 is None or v2 is None:
                    continue
                
                if v1 == v2:
                    var_stats[var]['agree'] += 1
                else:
                    var_stats[var]['disagree'] += 1
                    trans = f"{v1}->{v2}"
                    var_stats[var]['transitions'][trans] += 1
                    
                    if len(disagreement_examples[var]) < 3:
                        disagreement_examples[var].append({
                            'segment': seg_key,
                            'block': block_name,
                            'run1': v1,
                            'run2': v2
                        })
    
    # Print results
    print("="*70)
    print("VARIABLE INSTABILITY ANALYSIS (Run1 vs Run2)")
    print("="*70)
    
    results = []
    for var, stats in var_stats.items():
        total = stats['agree'] + stats['disagree']
        if total > 0:
            instability = 100 * stats['disagree'] / total
            results.append((var, instability, stats['disagree'], total, stats['transitions']))
    
    # Sort by instability
    results.sort(key=lambda x: -x[1])
    
    print("\nVariable Instability Rates (sorted worst to best):")
    print("-"*70)
    for var, rate, n_dis, total, trans in results:
        print(f"  {var:28s}: {rate:5.1f}% ({n_dis:3d}/{total} disagreements)")
        if trans and rate > 10:
            top_trans = trans.most_common(3)
            trans_str = ", ".join([f"{t}:{c}" for t,c in top_trans])
            print(f"    Common transitions: {trans_str}")
    
    # Show examples for worst variables
    print("\n" + "="*70)
    print("EXAMPLE DISAGREEMENTS (Variables with >10% instability)")
    print("="*70)
    
    for var, rate, _, _, _ in results:
        if rate > 10 and disagreement_examples[var]:
            print(f"\n{var} ({rate:.1f}% instability):")
            for ex in disagreement_examples[var][:2]:
                print(f"  Segment: {ex['segment']}, Block: {ex['block']}")
                print(f"  Run1={ex['run1']}, Run2={ex['run2']}")
    
    return results

if __name__ == '__main__':
    analyze_instability()
