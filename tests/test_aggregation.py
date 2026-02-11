"""Test aggregation math."""
import pandas as pd
from aggregation import (
    normalize_ordinal, compute_signed_score, compute_t4_score,
    compute_tenet_score_default, load_schema_config
)
from pathlib import Path

print('='*60)
print('AGGREGATION MATH VERIFICATION')
print('='*60)

# Load configs
var_configs, tenet_configs = load_schema_config(Path('data/formalism/config/label_schema.yaml'))

# Test 1: normalize_ordinal
print('\n1. NORMALIZE ORDINAL')
for x in [0, 1, 2, None]:
    n = normalize_ordinal(x)
    print(f'   x={x} → n={n}')

# Test 2: signed scores
print('\n2. SIGNED SCORES')
test_cases = [
    ('legal_intro', 2, +1),  # formalist variable
    ('policy_intro', 2, -1), # anti-formalist variable
    ('intervention_issue', 1, 0), # gate variable
]
for vname, x, expected_dir in test_cases:
    s = compute_signed_score(x, expected_dir)
    print(f'   {vname}={x}, dir={expected_dir:+d} → signed={s}')

# Test 3: T4 gate logic with custom scoring
print('\n3. T4 GATE LOGIC (CUSTOM SCORING)')
print('   Custom T4 scoring: Level 0→0.0, Level 1→+0.5(restraint), Level 2→-1.0(activism)')
test_rows = [
    (0, 0, 0.0, 1.0),    # intervention_issue=0 → neutral
    (0, 2, 0.0, 1.0),    # intervention_issue=0 → ignores authority
    (1, 0, 0.0, 1.0),    # authority=0 → neutral
    (1, 1, 0.5, 1.0),    # authority=1 → restraint (+0.5)
    (1, 2, -1.0, 1.0),   # authority=2 → activism (-1.0)
    (None, 1, None, 0.0),# intervention NULL → no coverage
]
all_t4_pass = True
for I, A, expected_score, expected_cov in test_rows:
    row = pd.Series({'intervention_issue': I, 'authority_to_intervene': A})
    score, cov = compute_t4_score(row, var_configs)
    match = (score == expected_score or (score is None and expected_score is None)) and abs(cov - expected_cov) < 0.001
    all_t4_pass = all_t4_pass and match
    mark = "✓" if match else "✗"
    print(f'   {mark} I={I}, A={A} → score={score} (expected {expected_score}), cov={cov}')

# Test 4: Full tenet computation example
print('\n4. TENET SCORE EXAMPLE (T1_legal_autonomy)')
# T1 has: legal_intro(+1), policy_intro(-1), ideological_intro(-1), extra_legal_research(-1)
test_row = pd.Series({
    'legal_intro': 2,          # +1 * (2/2) = +1.0
    'policy_intro': 1,         # -1 * (1/2) = -0.5
    'ideological_intro': 0,    # -1 * (0/2) = 0.0
    'extra_legal_research': 1, # -1 * (1/2) = -0.5
})
t1_conf = tenet_configs['T1_legal_autonomy']
score, cov = compute_tenet_score_default(test_row, t1_conf.scoring_variables, var_configs)
print('   legal_intro=2, policy_intro=1, ideological_intro=0, extra_legal=1')
print('   Signed: +1.0, -0.5, 0.0, -0.5')
print('   Mean: (+1.0 + -0.5 + 0.0 + -0.5) / 4 = 0.0')
print(f'   Computed: score={score}, coverage={cov}')
match1 = abs(score - 0.0) < 0.001
print(f'   Match: {"✓" if match1 else "✗"}')

# Test 5: Edge case - all absent
print('\n5. EDGE CASE: ALL 0s')
test_row = pd.Series({
    'legal_intro': 0,
    'policy_intro': 0,
    'ideological_intro': 0,
    'extra_legal_research': 0,
})
score, cov = compute_tenet_score_default(test_row, t1_conf.scoring_variables, var_configs)
print('   All variables = 0')
print('   All signed scores = 0.0')
print(f'   Computed: score={score}, coverage={cov}')
print('   Expected: 0.0 (neutral when all absent)')

# Test 6: Edge case - maximally anti-formalist
print('\n6. EDGE CASE: MAXIMALLY ANTI-FORMALIST')
test_row = pd.Series({
    'legal_intro': 0,          # +1 * (0/2) = 0.0
    'policy_intro': 2,         # -1 * (2/2) = -1.0
    'ideological_intro': 2,    # -1 * (2/2) = -1.0
    'extra_legal_research': 2, # -1 * (2/2) = -1.0
})
score, cov = compute_tenet_score_default(test_row, t1_conf.scoring_variables, var_configs)
print('   legal_intro=0, others=2')
print('   Signed: 0.0, -1.0, -1.0, -1.0')
print('   Mean: (0.0 + -1.0 + -1.0 + -1.0) / 4 = -0.75')
print(f'   Computed: score={score}')
match6 = abs(score - (-0.75)) < 0.001
print(f'   Match: {"✓" if match6 else "✗"}')

# Test 7: Maximally formalist for T1
print('\n7. EDGE CASE: MAXIMALLY FORMALIST T1')
test_row = pd.Series({
    'legal_intro': 2,          # +1 * (2/2) = +1.0
    'policy_intro': 0,         # -1 * (0/2) = 0.0
    'ideological_intro': 0,    # -1 * (0/2) = 0.0
    'extra_legal_research': 0, # -1 * (0/2) = 0.0
})
score, cov = compute_tenet_score_default(test_row, t1_conf.scoring_variables, var_configs)
print('   legal_intro=2, others=0')
print('   Signed: +1.0, 0.0, 0.0, 0.0')
print('   Mean: +1.0 / 4 = +0.25')
print(f'   Computed: score={score}')
match7 = abs(score - 0.25) < 0.001
print(f'   Match: {"✓" if match7 else "✗"}')

print('\n' + '='*60)
all_pass = match1 and match6 and match7 and all_t4_pass
if all_pass:
    print('✓ All aggregation math checks passed')
else:
    print('✗ Some checks failed')
print('='*60)
