import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_size_robustness import KEY, RUNS, assign_size_groups, h3_differences, h6_output, score_size_groups, validate_model


def toy():
    return pd.DataFrame({"asset": list("KJIHGFEDCBA"), "signal_date": pd.Timestamp('2012-01-31'),
                         "proxy_mktcap": [np.nan,.95,.85,.7,.5,.3,.1,0,-.5,-.5,-.5],
                         "label_available": [True]*10+[False]})


def test_sort_before_label_and_floor_with_deterministic_ties():
    pool = toy().set_index(KEY)
    result = assign_size_groups(pool)
    small = result.loc[result.H6.eq('Bottom 30%')]
    assert sorted(small.index.get_level_values('asset')) == ['A','B','C']
    assert not small.loc[('A',pd.Timestamp('2012-01-31')),'label_available']
    assert result.H6.value_counts().to_dict() == {'Top 70%':7,'Bottom 30%':3,'MARKET_CAP_MISSING':1}
    assert result.H3.value_counts().to_dict() == {'Large tercile':4,'Middle tercile':3,'Small tercile':3,'MARKET_CAP_MISSING':1}
    reverse_asof = pool.assign(label_available=~pool.label_available).iloc[::-1]
    pd.testing.assert_series_equal(result.H6.sort_index(),assign_size_groups(reverse_asof).H6.sort_index())


def test_mismatching_prediction_labels_are_rejected():
    data = toy().set_index(KEY).sort_index()
    truth = data.assign(label_month='2012-02',label_end_date=pd.Timestamp('2012-02-29'),source_version='mock',
                        excess_return=np.where(data.label_available,.03,np.nan))
    block = truth.reset_index().rename(columns={'source_version':'data_version','excess_return':'y_true'}).assign(y_pred=.1)
    assert len(validate_model(block,truth,('RF','F2'))) == len(truth)
    block.loc[1,'y_true'] = .11
    with pytest.raises(ValueError,match='共同有效标签'):
        validate_model(block,truth,('RF','F2'))


def test_h6_and_h3_keep_all_models_and_common_subgroup_samples():
    frames = [toy().assign(signal_date=pd.Timestamp(s),label_month=m) for s,m in [('2012-01-31','2012-02'),('2020-06-30','2020-07')]]
    base = pd.concat(frames,ignore_index=True).set_index(KEY).sort_index()
    ranks = assign_size_groups(base[['proxy_mktcap']]).join(base[['label_available','label_month']])
    truth = base.assign(excess_return=np.where(base.label_available,np.arange(len(base))/100,np.nan))
    forecasts = {p: np.arange(len(base))/100 for p in RUNS}
    metrics, coverage, _ = score_size_groups(truth,ranks,forecasts)
    h6 = h6_output(metrics)
    assert len(h6)==90 and h6.groupby(['period','size_group']).n.nunique().eq(1).all()
    assert h6.query("period=='extended' and size_group=='Bottom 30%'").n.eq(4).all()
    assert h6.query("period=='extended' and size_group=='Bottom 30%'").valid_rank_ic_months.eq(2).all()
    assert coverage.query("analysis=='H6' and size_group=='MARKET_CAP_MISSING'").scored_asset_months.eq(0).all()
    assert len(h3_differences(metrics))==7*3*3*4
