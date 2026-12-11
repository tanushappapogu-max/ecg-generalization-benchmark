import pandas as pd
import pytest

from src.evaluation.restore_historical_uncertainty import LABELS, LEGACY, restore


def fixture_inputs(tmp_path):
    archive = tmp_path / 'archive'; archive.mkdir()
    manifests = tmp_path / 'manifests'; manifests.mkdir()
    rows = {'architecture': ['model'], 'source_dataset': ['set'], 'target_dataset': ['set'],
            'mapping_variant': ['consensus_five_class'], 'record_count': [2], 'macro_auroc': [.8]}
    for label in LABELS:
        rows[f'auroc_{label}'] = [.8]
    ref = pd.DataFrame(rows); ref_path = tmp_path / 'reference.csv'; ref.to_csv(ref_path,index=False)
    ref.rename(columns={f'auroc_{label}': f'auroc_{old}' for label,old in LEGACY.items()}).to_csv(archive/'model_five_label.csv',index=False)
    pd.DataFrame([{'architecture':'model','source_dataset':'set','target_dataset':'set',
                   'metric':metric,'bootstrap_requested_replicates':100,'bootstrap_valid_replicates':90,
                   'ci_95_lower':.6,'ci_95_upper':.95} for metric in ['macro_auroc']+[f'auroc_{x}' for x in LABELS]]).to_csv(archive/'model_bootstrap_ci.csv',index=False)
    pd.DataFrame({'split':['test','test'],**{label:[0,1] for label in LABELS}}).to_csv(manifests/'set_week2.csv',index=False)
    return archive,ref_path,manifests


def test_restore_preserves_historical_provenance_and_counts(tmp_path):
    archive,ref,manifests = fixture_inputs(tmp_path)
    out=tmp_path/'output';status=restore(archive,ref,manifests,out)
    rows=pd.read_csv(out/'uncertainty_historical_intervals.csv')
    assert status['restored_rows']==6
    assert rows.resampling_unit.eq('record').all()
    assert rows.interval_origin.eq('restored_historical_summary_not_recomputed').all()
    assert rows.loc[rows.metric.ne('macro_auroc'),'positive_count'].eq(1).all()


def test_restore_rejects_wrong_original_point_results(tmp_path):
    archive,ref,manifests = fixture_inputs(tmp_path)
    p=archive/'model_five_label.csv';f=pd.read_csv(p);f.loc[0,'macro_auroc']=.7;f.to_csv(p,index=False)
    with pytest.raises(ValueError,match='differ from reference'):
        restore(archive,ref,manifests,tmp_path/'out')
