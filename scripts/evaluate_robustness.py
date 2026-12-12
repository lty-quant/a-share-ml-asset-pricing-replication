"""Task 11：复用 Batch 2 冻结预测和 Task 10 组合结果完成既定稳健性分析。"""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audit_existing_data import ROOT, fingerprint
from .evaluate_monthly_portfolios import COSTS, LOCAL
from .evaluate_size_robustness import GROUPS, PERIODS, SMOKE, h3_differences, h6_output, load_frozen, score_size_groups
from .reconcile_csmar_history import write_csv
from .train_oos_models import git_version


BASE = ROOT / "outputs"
STRATEGY = ["model_id", "feature_set", "portfolio", "weight_method"]
MANIFEST = [
    ("H3", "exploratory", "检查流动性代理增量是否随市值变化", "每信号日市值三等组；F3/F2 同标签评分", "robustness_results.csv;size_group_coverage.csv"),
    ("H4", "exploratory", "原论文期后预测能力", "沿用 Task 09 可比期与后论文期结果；同特征 OLS 为参照", "robustness_results.csv"),
    ("H5", "descriptive_limited_coverage", "复用论文式组合经济价值", "D10、1/N 与 H00300 配对可用月；D10-D1 单列", "robustness_results.csv"),
    ("H6", "descriptive_approved_after_main_oos", "对照原论文树模型市值异质性", "按信号日 floor(0.30*N)，市值平均秩并列按代码；三段时期、共同标签", "size_group_model_comparison.csv;size_group_coverage.csv;size_group_monthly_rank_ic.csv;size_group_assignments.parquet;figures/h6_r2.png;figures/h6_rank_ic.png"),
    ("EW_VW", "descriptive", "等权与市值加权的权重敏感性", "仅比较两种权重都能评价的同一组合月份", "robustness_results.csv"),
    ("COST", "descriptive", "预设往返成本敏感性", "0/20/40/60/80 bp；五档费用共有月对照，另记单档覆盖", "robustness_results.csv"),
    ("RF_DIV12", "descriptive", "冻结 B2 简单除 12 敏感性", "同一已核验利率观察；D10 与指数的同月超额收益诊断；收益标签不变", "robustness_results.csv"),
    ("DATA_LIMITS", "diagnostic", "记录停牌、ST 与价格两源限制", "只用既有价格比较与历史状态覆盖；不放宽 unknown 或估值规则", "robustness_results.csv"),
    ("PAPER", "descriptive", "对照原论文 Table 1、Table 6 与 Figure 5", "同历时，披露股票池、变量、损失、组合验证设计差异", "paper_tree_comparison.csv"),
]


def row(analysis, period, metric, estimate, baseline=np.nan, n_months=None, **details):
    return dict(analysis=analysis, period=period, metric=metric, estimate=estimate, baseline=baseline,
                delta=estimate-baseline, n_months=n_months, classification="descriptive", **details)


def h4_results(metrics):
    out = []
    late = metrics.loc[metrics['sample'].eq('2020-07_to_2026-06')]
    old = metrics.loc[metrics['sample'].eq('2012-01_to_2020-06')].set_index(['model_id','feature_set'])
    ols = late.loc[late.model_id.eq('OLS')].set_index('feature_set')
    if len(late) != 15 or not late.months.eq(72).all() or not late.n.eq(late.n.iloc[0]).all():
        raise ValueError("H4 与已验收的后论文期预测覆盖不一致")
    for r in late.itertuples(index=False):
        for metric in ['r2_oos','mse','mae','spearman_ic_mean']:
            fields = dict(model_id=r.model_id, feature_set=r.feature_set, n_asset_months=r.n)
            out.append(row('H4','post_paper',metric,getattr(r,metric),old.loc[(r.model_id,r.feature_set),metric],r.months,
                           comparison='post_minus_paper_comparable',**fields))
            out.append(row('H4','post_paper',metric,getattr(r,metric),ols.loc[r.feature_set,metric],r.months,
                           comparison='post_same_feature_ols',**fields))
    for model, features in late.groupby('model_id', sort=False):
        f = features.set_index('feature_set')
        for metric in ['r2_oos','mse','mae','spearman_ic_mean']:
            out.append(row('H4','post_paper',metric,f.loc['F3',metric],f.loc['F2',metric],72,
                           comparison='post_F3_minus_F2',model_id=model,feature_set='F3',n_asset_months=f.loc['F3','n']))
    return pd.DataFrame(out).assign(classification='exploratory')


def compare_portfolios(monthly, scenarios, risk_free):
    rows = []
    for period, (first, last) in PERIODS.items():
        local = monthly.loc[monthly.label_month.between(first,last)]
        costs = scenarios.loc[scenarios.label_month.between(first,last)]
        index = local.loc[local.portfolio.eq('CSI300_TOTAL_RETURN')].set_index('label_month').gross_return
        pool = local.loc[local.portfolio.eq('1/N')].set_index('label_month').gross_return
        if not index.index.is_unique or not index.notna().all():
            raise ValueError("H5 依赖已核验的逐月 H00300")
        for values, table in local.groupby(STRATEGY,sort=False):
            model, feature, portfolio, weights = values
            fields = dict(zip(STRATEGY,values))
            gross = table.set_index('label_month').gross_return
            if portfolio.startswith('D'):
                rows.append(row('H5',period,'gross_return_coverage',gross.notna().mean(),n_months=gross.notna().sum(),
                                comparison='own_available_months', eligible_months=len(gross),**fields))
            if portfolio in ('D10','1/N','CSI300_TOTAL_RETURN'):
                # 只以相同日期作成对对照，并另记单边可评价日期数量。
                candidates = [('gross',gross)]
                if portfolio=='D10':
                    chosen = costs.loc[costs.model_id.eq(model)&costs.feature_set.eq(feature)&costs.portfolio.eq(portfolio)&
                                       costs.weight_method.eq(weights)&costs.cost_bps.eq(40)].set_index('label_month').net_return
                    candidates.append(('net_40bp',chosen))
                for return_type, ret in candidates:
                    if portfolio!='CSI300_TOTAL_RETURN':
                        for name, ref in [('H00300',index),('1/N',pool)]:
                            if portfolio==name:
                                continue
                            pair = pd.concat([ret.rename('portfolio'),ref.rename('reference')],axis=1).dropna()
                            rows.append(row('H5',period,'paired_mean_monthly_return',pair.portfolio.mean(),pair.reference.mean(),len(pair),
                                            comparison=name,return_type=return_type,eligible_months=len(ret),**fields))
                    rates = risk_free.reindex(ret.index)
                    if rates.isna().any().any():
                        raise ValueError("已冻结的 B2 利率观察无法与组合月一一对应")
                    rows.append(row('RF_DIV12',period,'mean_monthly_excess_return', (ret-rates.rf_sensitivity_div12).mean(),
                                    (ret-rates.rf_return).mean(),ret.notna().sum(),comparison='div12_minus_compounded',return_type=return_type,**fields))
        candidate = local.loc[local.model_id.ne('benchmark')]
        ew_vw = candidate.pivot(index=['model_id','feature_set','portfolio','label_month'],columns='weight_method',values='gross_return').reset_index()
        for (model,feature,portfolio), group in ew_vw.groupby(['model_id','feature_set','portfolio'],sort=False):
            pair = group[['EW','VW']].dropna()
            rows.append(row('EW_VW',period,'paired_mean_monthly_return',pair.EW.mean(),pair.VW.mean(),len(pair),
                            comparison='EW_minus_VW',model_id=model,feature_set=feature,portfolio=portfolio,
                            ew_available=group.EW.notna().sum(),vw_available=group.VW.notna().sum(),eligible_months=len(group)))
        cost_groups = costs.loc[costs.portfolio.ne('D10-D1') & costs.portfolio.ne('CSI300_TOTAL_RETURN')]
        for values, group in cost_groups.groupby(STRATEGY,sort=False):
            grid = group.pivot(index='label_month',columns='cost_bps',values='net_return').reindex(columns=COSTS)
            common = grid.dropna()
            for bps in COSTS:
                rows.append(row('COST',period,'paired_mean_monthly_net_return',common[bps].mean(),common[0].mean(),len(common),
                                comparison='cost_minus_0bp_same_months',cost_bps=bps,eligible_months=len(grid),
                                native_available=grid[bps].notna().sum(),**dict(zip(STRATEGY,values))))
    return pd.DataFrame(rows)


def existing_diagnostics(labels, hist, months):
    records = []
    for period, (first,last) in PERIODS.items():
        selected = labels.loc[labels.label_month.between(first,last)]
        quotes = selected.teacher_minus_total_return.dropna()
        window = hist.loc[hist.label_month.isin(months[months.between(first,last)])]
        if len(window)!=window.label_month.nunique() or len(window)!=months[months.between(first,last)].nunique():
            raise ValueError("历史状态覆盖表与冻结预测月份不一致")
        records.extend([
            row('DATA_LIMITS',period,'teacher_csmar_abs_return_difference_gt_100bp',int(quotes.abs().gt(.01).sum()),
                n_months=selected.label_month.nunique(),n_asset_months=len(quotes),comparison='existing_price_overlap_check'),
            row('DATA_LIMITS',period,'minimum_historical_joint_status_coverage',window.joint_coverage.min(),n_months=len(window),
                comparison='frozen_A1_diagnostic'),
            row('DATA_LIMITS',period,'historical_unknown_asset_months',int(window.unknown.sum()),n_months=len(window),
                comparison='frozen_A2_diagnostic'),
        ])
    return pd.DataFrame(records).assign(classification='diagnostic')


def paper_comparison(h6, metrics):
    # Leippold et al. Table 1，已发表的月度 OOS R² 小数口径。
    published = {"GBRT": [.0271, .0727, -.0038], "RF": [.0244, .0610, -.0004]}
    rows = []
    for model, vals in published.items():
        for group, paper in zip(['All',*GROUPS['H6']],vals):
            selected = (metrics.loc[metrics['sample'].eq('2012-01_to_2020-06') & metrics.model_id.eq(model)] if group=='All' else
                        h6.loc[h6.period.eq('paper_comparable') & h6.model_id.eq(model) & h6.size_group.eq(group)])
            for item in selected.itertuples(index=False):
                rows.append(dict(model_id=model,local_feature_set=item.feature_set,size_group=group,local_r2=item.r2_oos,paper_r2=paper,
                                 local_asset_months=item.n,period='2012-01_to_2020-06', comparison_basis='same_calendar_different_sample_and_model',
                                 source='Leippold, Wang & Zhou (2022), Table 1 and section 3.1.2'))
    return pd.DataFrame(rows)


def figures(dest, h6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    folder = dest / 'figures'
    folder.mkdir(exist_ok=True)
    order = list(dict.fromkeys(h6.model_id+' / '+h6.feature_set))
    for metric, name, axis in [('r2_oos','h6_r2','Pooled OOS R² (%)'), ('mean_rank_ic','h6_rank_ic','Mean monthly Rank IC')]:
        fig, axes = plt.subplots(1,3,figsize=(15,6),layout='constrained',sharey=True)
        for ax, period in zip(axes, PERIODS):
            plot = h6.loc[h6.period.eq(period)].assign(experiment=lambda x:x.model_id+' / '+x.feature_set)
            pivot = plot.pivot(index='experiment',columns='size_group',values=metric).reindex(index=order,columns=GROUPS['H6'])
            factor = 100 if metric=='r2_oos' else 1
            (pivot*factor).plot.barh(ax=ax,color=['#1c6387','#c1853c'],legend=ax is axes[-1])
            ax.axvline(0,color='#222222',lw=.7)
            ax.set(title=period.replace('_',' '),xlabel=axis,ylabel='')
        fig.suptitle('H6 | Frozen predictions by signal-date market-cap group')
        fig.savefig(folder/f'{name}.png',dpi=160)
        plt.close(fig)


def main(smoke):
    start = datetime.now(LOCAL)
    dest = BASE / ('task11_smoke' if smoke else 'robustness')
    dest.mkdir(parents=True,exist_ok=True)
    meta10 = json.loads((BASE/'portfolio/metadata.json').read_text(encoding='utf-8'))
    if (meta10['status'],meta10['benchmark_kind'],meta10['benchmark_return_rows'])!=('COMPUTED','total_return',174):
        raise ValueError("Task 10 的全收益基准依赖尚未通过")
    register = pd.DataFrame(MANIFEST,columns=['analysis','classification','motivation','settings','outputs'])
    register['status'] = 'REGISTERED'
    write_csv(register,dest/'robustness_manifest.csv')
    truth, membership, predictions, hashes = load_frozen(smoke)
    scored, coverage, ic = score_size_groups(truth,membership,predictions)
    full = h6_output(scored)
    portfolio = BASE/'portfolio'
    official = [BASE/'evaluation'/name for name in ['model_metrics.csv','monthly_ic.csv','hypothesis_tests.csv','coverage.csv']]
    input_files = [*official, portfolio/'monthly_returns.csv',portfolio/'cost_scenarios.csv', portfolio/'metadata.json',
                   BASE/'labels/y_monthly.parquet',BASE/'csmar_history/20261211_batch1/historical_universe_coverage_monthly.csv']
    hashes.update({f.relative_to(ROOT).as_posix():fingerprint(f)[2] for f in input_files})
    metrics = pd.read_csv(official[0])
    month = membership.label_month.reset_index(drop=True)
    returns = pd.read_csv(input_files[4],keep_default_na=False,na_values=[''])
    scenarios = pd.read_csv(input_files[5],keep_default_na=False,na_values=[''])
    history = pd.read_csv(input_files[8])[['next_month_end','joint_coverage','unknown']]
    history['label_month'] = history.next_month_end.str[:7]
    y = pd.read_parquet(input_files[7],columns=['label_month','rf_return','rf_sensitivity_div12','teacher_minus_total_return'],
                        filters=[('label_month','in',SMOKE)] if smoke else [('label_month','>=','2012-01')])
    rates = y[['label_month','rf_return','rf_sensitivity_div12']].drop_duplicates().set_index('label_month')
    if not rates.index.is_unique or returns.cash_weight.fillna(0).gt(0).any():
        raise ValueError("RF 敏感性需要同月唯一利率与无现金持仓，现有实现未覆盖此情形")
    scored_portfolio = compare_portfolios(returns.loc[returns.label_month.isin(month)],scenarios.loc[scenarios.label_month.isin(month)],rates)
    results = pd.concat([h3_differences(scored),h4_results(metrics),scored_portfolio,existing_diagnostics(y,history,month)],ignore_index=True)
    write_csv(results,dest/'robustness_results.csv')
    write_csv(full,dest/'size_group_model_comparison.csv')
    write_csv(coverage,dest/'size_group_coverage.csv')
    write_csv(ic.loc[ic.analysis.eq('H6')],dest/'size_group_monthly_rank_ic.csv')
    write_csv(paper_comparison(full,metrics),dest/'paper_tree_comparison.csv')
    membership.reset_index().to_parquet(dest/'size_group_assignments.parquet',index=False)
    figures(dest,full)
    if any(fingerprint(f)[2]!=hashes[f.relative_to(ROOT).as_posix()] for f in official):
        raise ValueError("Task 09 官方评价文件发生变更")
    status = register.analysis.map({"H5":"COMPLETED_WITH_COVERAGE_LIMIT", "PAPER":"COMPLETED_WITH_DESIGN_DIFFERENCES"}).fillna('COMPLETED')
    register['status'] = status
    write_csv(register,dest/'robustness_manifest.csv')
    version = dict(started_at=start.isoformat(),ended_at=datetime.now(LOCAL).isoformat(),git=git_version(),smoke=smoke,
                   sources=hashes,source_versions=sorted(truth.source_version.unique()),periods=PERIODS,
                   trained_model_seed=42,task11_random_seed=None,execution_status='COMPUTED',
                   code_sha256={p.name:fingerprint(p)[2] for p in [Path(__file__),Path(__file__).with_name('evaluate_size_robustness.py')]},
                   experiments=len(predictions),signal_months=truth.label_month.nunique(),eligible_asset_months=len(truth),
                   missing_size_asset_months=int(membership.proxy_mktcap.isna().sum()),h6_rows=len(full),robustness_rows=len(results))
    (dest/'metadata.json').write_text(json.dumps(version,indent=2),encoding='utf-8')
    scoped = full.loc[full.model_id.isin(['OLS','RF','GBRT']) & full.feature_set.eq('F3')]
    lines = ['# Task 11 本地计算摘要','','| 时期 | 市值组 | 模型（F3） | OOS R² | 平均 Rank IC |','| --- | --- | --- | ---: | ---: |']
    lines.extend(f'| {r.period} | {r.size_group} | {r.model_id} | {r.r2_oos:.3%} | {r.mean_rank_ic:.4f} |' for r in scoped.itertuples(index=False))
    (dest/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f"Task 11 | models={len(predictions)}, months={version['signal_months']}, H6={len(full)}, robustness={len(results)}",flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args().smoke)
