"""Consume the user's conditional launch grant without inventing independent acceptance."""
from pathlib import Path
from . import archival_contract as archive
from .campaign_preparation import binding
from .provenance import digest
from .restricted_capability import ROOT, require
from .three_team_pilot_audit import normal_exit

PRIOR = ROOT/'tmp/p3bj-independent-review-01/review/run-manifest.json'
PRIOR_SHA = '5185f4ba3f6f5af0b0de06585c911f02645273e1ee2e9bf024c3e28610952fc1'
AUTHORIZATION = 'After fixing those issues, you can launch the long run'


def validate_acceptance(receipt, proposal, path):
    prior = archive.manifest(archive.checked(receipt['prior_independent_review']))
    require(Path(receipt['prior_independent_review']['path']).resolve() == PRIOR.resolve()
        and receipt['prior_independent_review']['sha256'] == PRIOR_SHA
        and prior['schema'] == 'p3bj-independent-integrated-review-v1'
        and prior['accepted'] is False and prior['status'] == 'CHANGES_REQUIRED',
        'Original independent findings must remain preserved')
    approval = archive.manifest(archive.checked(receipt['human_authorization']))
    require(approval['schema'] == 'human-conditional-learning-launch-v1'
        and approval['authorization_quote'] == AUTHORIZATION
        and approval['authorization_sha256'] == digest(AUTHORIZATION)
        and approval['proposal'] == binding(path)
        and approval['prior_review'] == receipt['prior_independent_review']
        and approval['budget'] == proposal['budget'] and approval['training_teams'] == 3
        and approval['new_team_admission'] is False and approval['launch_approved'] is True,
        'Exact conditional human launch grant required')
    validation = archive.manifest(archive.checked(receipt['repair_validation']))
    require(validation['schema'] == 'learning-experiment-repair-validation-v1'
        and validation['proposal'] == binding(path) and validation['source_digest'] == proposal['source_digest']
        and validation['prior_review'] == receipt['prior_independent_review']
        and validation['diagnostic'] == receipt['diagnostic'] and validation['passed'] is True
        and validation['valid_masked_update_pass'] is True and validation['all_corruption_controls_reject'] is True
        and validation['parity_all36_strata_pass'] is True and validation['independent_acceptance_claimed'] is False,
        'Both review repairs require completed self-validation evidence')
    for key in ('tests_command', 'diagnostic_command', 'audit_command'):
        normal_exit(archive.strict_json(archive.checked(validation[key])), outer=True)
    require(proposal['budget']['primary_training_games'] == 24576
        and proposal['budget']['total_backend_executions'] == 37488
        and proposal['budget']['maximum_primary_optimizer_steps'] == 768
        and proposal['design']['parity_contexts_per_arm_seed'] == 36,
        'Conditional approval covers the reviewed scope plus complete parity only')

