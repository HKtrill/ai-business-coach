from copy import deepcopy
from time import perf_counter

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from feature_research import arbiter_predictive as run, arbiter_predictive_report as report
from tests.feature_research.test_pr43_stage4_nested import _table


def test_bootstrap_ap_preserves_ties_and_zero_weight_groups():
    p = np.array([1.,.8,.8,.4,.4,0])
    y = np.array([0,1,0,1,1,0])
    w = np.array([0,2,1,3,0,1])
    assert report.bootstrap_ap(y,p)(w) == pytest.approx(average_precision_score(y,p,sample_weight=w))


def test_fit_failure_is_debited_before_retry_or_cap():
    budget = run.Budget(run.reg.protocol()['budget'],perf_counter(),lambda e:None)
    budget.caps['maps'] = 1
    with pytest.raises(ValueError):
        budget.fit('maps','first',int,'bad')
    with pytest.raises(TimeoutError):
        budget.fit('maps','second',int,'2')
    assert budget.events[0]['status']=='failed or stopped' and budget.counts['maps']==1


def test_full_pipeline_seals_before_replay(monkeypatch,tmp_path):
    table = _table().assign(router_confidence=.5,stage3_raw=.1)
    table = table[list(run.final_upstream_inputs.baseline.COLUMNS)]
    tables = {u:table.copy() for u in run.n.UPSTREAMS}
    outer,inner = run.n.nested_folds(tables)
    protocol = run.reg.protocol()
    receipt = {'content_sha256':'test only','parents':{},'boundary':{'tables_sha256':{
        u:run.n._digest(t) for u,t in tables.items()}}}
    rng = np.random.default_rng(42)
    design = {}
    proc, arrays, selections, gates = {}, {}, {}, []
    for arm in tables:
        models = [run.pred.comp.FORMULA.fit(run.n.FORMULA,table[outer!=k]) for k in inner]
        params = [dict(id=i) for i in range(12)]
        proc[arm] = dict(glass_formula=dict(configuration=models),meta_xgb=dict(candidates=params,
            selection=[dict(chosen=0)]*5),meta_xgb_accepted_params=dict(candidates=[params[0]]))
        for tag,num in [('meta_xgb',12),('meta_xgb_accepted_params',1)]:
            arrays[f'{arm}.{tag}.inner.ranking'] = rng.random((num,5,len(table)))
            arrays[f'{arm}.{tag}.outer.ranking'] = rng.random(len(table))
        selections[arm] = dict(selection=[dict(configurations={})]*5)
        gates.extend(dict(upstream=arm,outer_fold=k,status='not met') for k in inner)
    manifest = {}
    for arm in tables:
        design[arm] = dict(design=[])
        for k in inner:
            at = outer==k
            frame = run.pred.formula(proc[arm]['glass_formula']['configuration'][k],table[at].drop(columns='y'),False)
            if k==0:
                columns = {col:np.empty(len(table)) for col in ('ranking','confidence','decision')}
            for col in columns:
                columns[col][at] = frame[col]
            raw = arrays[f'{arm}.meta_xgb.inner.ranking'][:,k,~at]
            frames = [run.pd.DataFrame({'ranking':p}) for p in raw]
            chosen,_ = run.n.MetaXGB([]).select(frames,table.y[~at].to_numpy(),inner[k])
            proc[arm]['meta_xgb']['selection'][k] = dict(chosen=chosen)
            design[arm]['design'].append(dict(meta=dict(f2_winner=chosen,logloss_winner=chosen)))
        for col,values in columns.items():
            manifest[f'{arm}.glass_formula.outer.{col}'] = dict(sha256=run.n._array_digest(values),dtype=values.dtype.str)
    hist = dict(nested_references=dict(procedures=proc,predictions=dict(arrays=manifest)),voter_diagnostics=dict(route_coefficients=gates),
                linear_arbiter=dict(results=selections),stage4_comparators=dict(results=design))
    comp = {f'{arm}.{k}.{i}.outer_raw':rng.random(sum(outer==k))
            for arm in tables for k in inner for i in range(12)}
    monkeypatch.setattr(run,'verified',lambda:(tables,receipt))
    monkeypatch.setattr(run,'history',lambda *args:(hist,dict(nested_references=arrays,stage4_comparators=comp)))
    monkeypatch.setattr(run.reg,'verify',lambda _:receipt)
    monkeypatch.setattr(run.reg,'ROOT',tmp_path)
    protocol['endpoints']['uncertainty']['replicates']=8
    monkeypatch.setattr(run.reg,'protocol',lambda:protocol)
    monkeypatch.setattr(report,'replay_parents',lambda record,arm,k,outside,warm:
                        (proc[arm],'not met',arrays[arm+'.meta_xgb.inner.ranking'][:,k,~outside]))
    # One incomplete warm search. Its fixed control uses a different proposal.
    arrays['glass.meta_xgb.inner.ranking'][3,1,outer!=1] = np.nan
    identity = run.execute()
    seal, scores = report.load(identity)
    for prefix, part in seal['folds'].items():
        assert not part['issues']
        assert part['counts']['formula']==3 and 'trees' not in part['counts']
        arm, fold = prefix.split('.')
        locks, local = report.fitting_local(identity,arm,int(fold))
        assert locks==part['locks'] and all('.outer.' not in key for key in local)
        if prefix=='glass.1':
            assert locks['meta']['disposition']==locks['meta_logloss']['disposition']=='unavailable'
            assert locks['meta_fixed']['disposition']=='diagnostic only'
            assert locks['formula']['disposition']=='eligible'
            assert not any('.meta.inner.' in key for key in local)
        np.testing.assert_array_equal(local['inner_label.'+fold],table.y[outer!=int(fold)])
        lin = part['locks']['linear']
        assert lin['selected'] and len(lin['trials'])>=6
        assert part['counts']['ridge']<=62 and part['counts']['maps']<=10
        for fit in lin['fits'].values():
            if 'beta' in fit:
                assert min(fit['beta'][1:])>=0
        assert len(scores[prefix+'.linear.outer.logit'])==sum(outer==int(prefix[-1]))
    part = deepcopy(seal)
    part['accounting']['completed']['maps'] += 1
    plan = run.records.read_run_record(identity,'predictive_plan',root=tmp_path)
    with pytest.raises(ValueError,match='Total fit accounting'):
        report.verify_accounting(part,plan)
    part = deepcopy(seal)
    part['folds']['glass.0']['locks']['linear']['global_selected'] = 'wrong'
    with pytest.raises(ValueError,match='Linear selection replay'):
        report.verify_selection(part,'glass',0,scores.__getitem__)
    part['folds']['glass.0']['locks']['meta']['candidate'] = -1
    with pytest.raises(ValueError,match='Meta selection replay'):
        report.verify_selection(part,'glass',0,scores.__getitem__)
    replay = report.report(identity)
    assert replay['paired_ap']['glass.normalized / glass.formula']['interval']==[0,0]
    assert replay['metrics']['glass.meta']['folds_unavailable']=={'1':'Incomplete twelve-proposal search'}
    assert 'pooled' in replay['metrics']['glass.meta_fixed']
    assert run.records.content_digest(replay)==run.records.read_run_record(identity,'full_coverage',
                                                                           root=tmp_path)['content_sha256']
    archive = tmp_path/identity/run.n.PREDICTIONS
    with np.load(archive) as z:
        contents = dict(z)
    contents['y'] = 1-contents['y']
    np.savez(archive,**contents)
    with pytest.raises(ValueError,match='predictions'):
        report.load(identity)


def test_calibration_tie_and_cut_equality():
    raw = run.pred.BASE
    mapped = (.01,False,True,False)
    other = (.1,False,False,False)
    stats = {raw:dict(ap=.6,loss=.2,brier=.2),mapped:dict(ap=.6,loss=.201,brier=.19),
             other:dict(ap=.61,loss=.2,brier=.21)}
    assert run.pred.choose([raw,mapped],stats)==mapped
    assert run.pred.choose([raw,mapped,other],stats)==other
    scores = np.array([.1,.2,1/3,.5])
    cut = run.pred.full_cut([0,0,1,1],scores)
    assert cut==1/3 and run.pred.scalar(scores,cut)['decision'].tolist()==[0,0,1,1]


def test_conditional_route_requires_fitting_local_independent_support():
    table = _table(n=2500)
    table['route'] = np.tile(run.pred.linear.STATES, 834)[:len(table)]
    b = table.router_base_rate
    table['router_score'] = np.select([table.route=='pass1',table.route=='pass2'],[b*.04,b+(1-b)*.4],default=b)
    outer, inner = run.n.nested_folds({'glass':table})
    fit, evaluation = table[outer!=0], table[outer==0].drop(columns='y')
    for status in ('met','not met'):
        budget = run.Budget(run.reg.protocol()['budget'],perf_counter(),lambda e:None)
        result = run.pred.linear_partition(fit,evaluation,inner[0],budget,lambda *args:None,{},
                                           {'status':status})
        routes = [k for k in result['trials'] if k.endswith('_r1')]
        assert len(routes)==int(status=='met') and result['route_support']
        if routes and result['selected']==routes[0]:
            global_score = result['trials'][result['global_selected']]
            route_score = result['trials'][routes[0]]
            assert route_score['ap']-global_score['ap'] >= .005
            assert sum(a>b for a,b in zip(global_score['folds'],route_score['folds'])) >= 2


@pytest.mark.parametrize('failed',[None,3,12])
def test_cold_tree_budget_and_score_only_target(monkeypatch,failed):
    table = _table()
    outer, ids = run.n.nested_folds({'glass':table})
    train, target = table[outer!=0],table[outer==0].drop(columns='y')
    parameters = [dict(id=i) for i in range(12)]
    reference = dict(meta_xgb=dict(candidates=parameters,selection=[{'chosen':0}]),
                     meta_xgb_accepted_params=dict(candidates=[dict(id=12)]),
                     glass_formula=dict(configuration=[run.pred.comp.FORMULA.fit(run.n.FORMULA,train)]))
    monkeypatch.setattr(run.n.MetaXGB,'fit',lambda self,config,rows:(config,set(rows.index)))
    def score(self, model, rows):
        config, fitted = model
        assert 'y' not in rows and fitted.isdisjoint(rows.index)
        if config['id']==failed:
            raise ValueError('failed proposal')
        return run.pd.DataFrame(dict(ranking=rows.stage1_proba*(.8+config['id']/100)),index=rows.index)
    monkeypatch.setattr(run.n.MetaXGB,'score',score)
    locks = {}
    budget = run.Budget(run.reg.protocol()['budget'],perf_counter(),lambda e:None)
    run.controls(train,target,ids[0],outer,'glass',0,{'nested_references':{'procedures':{'glass':reference}}},
                 {},budget,lambda *args:None,locks)
    assert budget.counts['trees']<=42
    assert 'inner_key' in locks['formula']
    assert ('unavailable' in locks['meta_fixed'])==(failed==12)
    for name in ('meta','meta_logloss'):
        assert ('unavailable' in locks[name])==(failed==3)
    if failed is None:
        assert budget.counts['trees']>=41
    assert all(name in locks for name in ['formula','normalized','meta','meta_fixed','meta_logloss'])


def test_outer_sigmoid_with_matching_prior_penalty_uses_selected_oof_logits(monkeypatch):
    table = _table()
    outer,inner = run.n.nested_folds({'glass':table})
    train = table[outer!=0]
    spec = (.01,False,True,False)
    def select(screen,stats,gate,support):
        screen(spec)
        return spec, dict(selected=run.pred.spec_name(spec))
    monkeypatch.setattr(run.pred,'select_linear',select)
    prior = dict(global_anchor=[0]*4,beta=[0]*4,iterations=1,thresholds=run.pred.linear.cuts(train),
                 penalty=.01,correction_slope=0.,correction_intercept=99.)
    budget = run.Budget(run.reg.protocol()['budget'],perf_counter(),lambda e:None)
    streams = {}
    lock = run.pred.linear_partition(train,table[outer==0].drop(columns='y'),inner[0],budget,
                                     streams.__setitem__,{'global':prior},{'status':'not met'})
    mapper = lock['fits']['outer_map']
    assert budget.counts['maps']==4 and budget.events[-1]['key']=='outer_map'
    assert mapper['logits_sha256']==run.n._array_digest(streams[lock['inner_key']]['logit'])
    assert mapper['labels_sha256']==run.n._array_digest(train.y.to_numpy())
    assert mapper['intercept']!=99.
