"""Calibration check script for formalism pipeline components."""
import yaml
from pathlib import Path

# Load configs
config_dir = Path('data/formalism/config')
schema = yaml.safe_load(Path('data/formalism/config/label_schema.yaml').read_text())
prompts = yaml.safe_load(Path('data/formalism/config/prompts.yaml').read_text())
pipeline_config = yaml.safe_load((config_dir / 'pipeline_config.yaml').read_text())

print('='*60)
print('SCHEMA-PROMPT CALIBRATION CHECK')
print('='*60)

# Build lookup tables
schema_vars = {v['name']: v for v in schema['variables']}
prompt_blocks = prompts['blocks']

# Track all variables mentioned in prompts
prompt_vars = set()
for block_name, block in prompt_blocks.items():
    for key in block['expected_keys']:
        prompt_vars.add(key)

# Check 1: All schema variables have prompts (except mechanical)
print('\n1. SCHEMA → PROMPTS MAPPING')
missing_prompts = []
for vname, vconf in schema_vars.items():
    method = vconf.get('method', 'llm')
    if method == 'mechanical':
        print(f'   {vname}: mechanical (no prompt needed)')
    elif vname in prompt_vars:
        print(f'   {vname}: ✓ has prompt')
    else:
        print(f'   {vname}: ✗ MISSING PROMPT')
        missing_prompts.append(vname)

# Check 2: All prompt variables exist in schema
print('\n2. PROMPTS → SCHEMA MAPPING')
orphan_prompts = []
for vname in sorted(prompt_vars):
    if vname in schema_vars:
        print(f'   {vname}: ✓ in schema')
    else:
        print(f'   {vname}: ✗ NOT IN SCHEMA')
        orphan_prompts.append(vname)

# Check 3: Direction consistency
print('\n3. DIRECTION ENCODINGS')
for vname, vconf in schema_vars.items():
    d = vconf.get('direction', 0)
    role = vconf.get('aggregation_role', 'score')
    tenet = vconf.get('tenet', '?')
    # Handle custom direction (e.g., T4's authority_to_intervene)
    if isinstance(d, str):
        sign = d  # 'custom' or other string value
    else:
        sign = '+1' if d > 0 else ('-1' if d < 0 else '0')
    role_str = f'[{role}]' if role == 'gate' else ''
    print(f'   {vname}: direction={sign} {role_str} → {tenet}')

# Check 4: Tenet variable counts
print('\n4. TENET VARIABLE COUNTS')
tenet_summary = {}
for tkey, tconf in schema['tenets'].items():
    vars_list = tconf['variables']
    n_gate = sum(1 for v in vars_list if schema_vars.get(v,{}).get('aggregation_role')=='gate')
    n_score = len(vars_list) - n_gate
    print(f'   {tkey}: {len(vars_list)} vars ({n_score} scoring, {n_gate} gate)')
    tenet_summary[tkey] = {'total': len(vars_list), 'score': n_score, 'gate': n_gate}

# Check 5: Version alignment
print('\n5. VERSION ALIGNMENT')
print(f'   Schema version: {schema["schema_version"]}')
print(f'   Prompts version: {prompts["prompt_version"]}')
version_match = schema['schema_version'] == prompts['prompt_version']
print(f'   Match: {"✓" if version_match else "✗ MISMATCH"}')

# Check 6: Block structure
print('\n6. BLOCK STRUCTURE')
for block_name, block in prompt_blocks.items():
    scope = block.get('scope', 'unknown')
    keys = block['expected_keys']
    print(f'   {block_name}: scope={scope}, vars={keys}')

# Check 7: Aggregation module alignment
print('\n7. AGGREGATION MODULE CHECK')
try:
    from aggregation import load_schema_config, compute_t4_score
    var_configs, tenet_configs = load_schema_config(Path('data/formalism/config/label_schema.yaml'))
    
    print(f'   Loaded {len(var_configs)} variables')
    print(f'   Loaded {len(tenet_configs)} tenets')
    
    # Check T4 gate logic
    t4 = tenet_configs.get('T4_institutional_restraint')
    if t4:
        print(f'   T4 gate variable: {t4.gate_variable}')
        print(f'   T4 scoring variables: {t4.scoring_variables}')
    
    # Verify direction mappings
    direction_issues = []
    for vname, vconf in var_configs.items():
        schema_dir = schema_vars.get(vname, {}).get('direction', 0)
        if vconf.direction != schema_dir:
            direction_issues.append(f'{vname}: agg={vconf.direction}, schema={schema_dir}')
    
    if direction_issues:
        print(f'   ✗ Direction mismatches: {direction_issues}')
    else:
        print(f'   ✓ All directions match schema')
        
except Exception as e:
    print(f'   ✗ Error: {e}')

# Summary
print('\n' + '='*60)
print('SUMMARY')
print('='*60)
issues = []
if missing_prompts:
    issues.append(f'Missing prompts: {missing_prompts}')
if orphan_prompts:
    issues.append(f'Orphan prompts: {orphan_prompts}')
if not version_match:
    issues.append('Version mismatch')

if issues:
    print('ISSUES FOUND:')
    for issue in issues:
        print(f'   ✗ {issue}')
else:
    print('✓ All checks passed. Components are calibrated.')

# Print expected behavior summary
print('\n' + '='*60)
print('EXPECTED SCORE RANGES')
print('='*60)
print('''
Variable signed score: [-1, +1]
  - legal_intro (+1 direction): 0→0.0, 1→+0.5, 2→+1.0  (formalist)
  - policy_intro (-1 direction): 0→0.0, 1→-0.5, 2→-1.0 (anti-formalist)

Tenet score: mean of signed scores → [-1, +1]
  - +1.0 = maximally formalist
  - 0.0 = neutral/balanced
  - -1.0 = maximally anti-formalist

T4 custom scoring:
  - intervention_issue=0 → T4_score=0 (neutral, fully covered)
  - intervention_issue=1 and authority=0 → T4_score=0.0 (neutral)
  - intervention_issue=1 and authority=1 → T4_score=+0.5 (restraint=formalist)
  - intervention_issue=1 and authority=2 → T4_score=-1.0 (activism=anti-formalist)

Overall formalism: mean of tenet scores → [-1, +1]
  - formalism_0_100: 50 * (overall + 1) → [0, 100]
''')
