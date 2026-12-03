import numpy as np
import pytest

from feature_research import arbiter_operating as op, arbiter_transfer as transfer
from feature_research import stage4_policy


def sample():
    y = np.tile([0,1],180)
    ids = np.repeat(np.arange(3),120)
    frame = dict(ranking=np.where(y,.9,.1),decision=y.copy(),confidence=np.ones(len(y)),
                 terms=np.column_stack([y-.5,np.zeros((len(y),2))]))
    return y,ids,frame


def test_full_fallback_ties_and_signed_expansion():
    y,ids,f = sample()
    lock = op.select(f,y,ids,None,op.reg.protocol()['policy'])
    assert lock['expanded'] and lock['selected']['prescription']==1
    assert lock['selected']['cut']==0
    assert all(r['pooled']['coverage']==1 for r in lock['base'])
    assert not lock['base'][0]['eligible']


def test_identical_pooled_cut_blocks_inner_fold_recall_loss():
    y,ids,f = sample()
    f['confidence'][(ids==0)&(y==1)] = 0
    lock = op.select(f,y,ids,None,op.reg.protocol()['policy'])
    row = lock['base'][3]
    assert row['cut']==1 and row['folds'][0]['positive_kept']==0
    assert not row['eligible'] and lock['selected']['prescription']==1


def test_beneficial_deferral_and_fixed_action_costs():
    y,ids,f = sample()
    wrong = (np.arange(len(y))%10==0)
    f['decision'][wrong] = 1
    f['confidence'][wrong] = 0
    lock = op.select(f,y,ids,None,op.reg.protocol()['policy'])
    assert not lock['expanded'] and lock['selected']['cut']==1
    d,c,k = op.actions(f,lock['selected'])
    r = op.summary(y,d,k)
    assert r['wrong_deferred']==wrong.sum() and r['loss']==.025
    assert r['sensitivity']['0.5']==.05


def test_conditional_scalar_grid_and_calibration_failure():
    y,ids,f = sample()
    lock = op.select(f,y,ids,.5,op.reg.protocol()['policy'])
    assert {r['class_cut'] for r in lock['expanded']}=={.1,.2,1/3}
    assert op.select(f,y,ids,.5,op.reg.protocol()['policy'],f['ranking'])['selected'] is None  # .9/.1 on perfectly separated labels exceeds ECE limit


def test_transfer_priority_and_gross_flips(monkeypatch):
    ap = lambda x:dict(interval=[x,x],benefit=x)
    improved = dict(nontransfer='improved')
    comps = {'glass.normalized / glass.formula':improved,'glass.linear / glass.formula':improved,
             'blackbox.linear / blackbox.meta':dict(nontransfer='inconclusive'),
             'glass.normalized / glass.linear':dict(ap=ap(.002),loss=ap(-.002))}
    assert transfer.allocation(dict(comparisons=comps))==dict(glass=['normalized','linear'],blackbox=[])
    comps['glass.normalized / glass.linear']['loss']=ap(-.02)
    assert transfer.allocation(dict(comparisons=comps))['glass']==['linear','normalized']
    y,ids,f=sample()
    monkeypatch.setattr(op,'stratified_row_weights',lambda y,fold,n,seed:[np.ones(len(y),int)]*3)
    both=np.ones(len(y),bool)
    r=transfer.transfer_statistics(y,{'a':(y,both),'b':(1-y,both)},[('a','b')])
    assert r['status']=='failed' and r['contrasts']['a -> b']['delta'][5]==1


def test_evaluation_reuses_ap_and_replays_selected_actions(monkeypatch):
    y,ids,f=sample()
    fold=np.tile(np.arange(5),len(y)//5)
    a=dict(y=y,outer_fold=fold)
    parts={}
    full=dict(metrics={},paired_ap={})
    spec=op.reg.protocol()
    spec['endpoints']['uncertainty']['replicates']=5
    for arm in ('glass','blackbox'):
        for k in range(5):
            at=fold==k
            part=parts[f'{arm}.{k}']={}
            for name in ['formula','meta','linear']+(['normalized'] if arm=='glass' else []):
                fit={col:v[~at] for col,v in f.items()}
                part[name]=op.select(fit,y[~at],ids[~at],None if name in ('formula','normalized') else .5,spec['policy'])
                for col,v in f.items():
                    a[f'{arm}.{k}.{name}.outer.{col}']=v[at]
                full['metrics'][arm+'.'+name]=dict(probability_by_fold=[False]*5,folds=[{}]*5,pooled={'recall':1.})
    label='glass.normalized / glass.formula'
    full['paired_ap'][label]=dict(interval=[0,0],benefit=0,sd=0,role='primary AP')
    monkeypatch.setattr(op.predictive,'load',lambda _:({},a))
    parts['blackbox.1']['linear']['selected']=None
    parts['blackbox.3']['meta']={'disposition':'unavailable'}
    full['paired_ap']['blackbox.linear / blackbox.meta']=full['paired_ap'][label]
    result=op.evaluate(dict(partitions=parts),full,spec)
    unsupported=result['policies']['blackbox.linear']
    assert 'selected' not in unsupported and unsupported['0.5']['pooled']['rows']==len(y)
    assert set(result['policies']['blackbox.meta']['0.5']['folds'])=={'0','1','2','4'}
    assert result['comparisons']['blackbox.linear / blackbox.meta']=={'nontransfer':'inconclusive'}
    assert result['comparisons'][label]['nontransfer']=='comparable'
    assert result['comparisons'][label]['loss']['interval']==[0,0]
    assert result['matched']['0']['0.5'][1] is None
    assert result['policies']['glass.formula']['selected']['aurc']==0


def test_simulated_transfer_formula_replay_uses_cached_parameters(monkeypatch):
    from tests.feature_research.test_pr43_stage4_nested import _table
    from feature_research import holdout_evaluation as ev
    t = _table(n=3600)
    train,held = t.iloc[:3200],t.iloc[3200:].drop(columns='y')
    ids = op.n.FoldPlan.build(train.y,3,42).fold_id
    models = [transfer.pred.comp.FORMULA.fit(op.n.FORMULA,train[ids!=j]) for j in range(3)]
    historical = dict(formula=transfer.pred.comp.FORMULA.fit(op.n.FORMULA,train))
    import pandas as pd
    local = pd.concat([ev.formula(train[ids==j],models[j],True) for j in range(3)]).loc[train.index]
    outside = ev.formula(held,historical['formula'],True)
    historical['locked_prediction_digests']={'logit_margin':dict(fitting_oof=op.n._digest(local),
        full=op.n._digest(outside),average=op.n._digest(outside))}
    protocol = op.reg.protocol()
    def exercise(memo):
        budget = transfer.TransferBudget(protocol,memo)
        lock,score=transfer.prepare('normalized',train,historical,
                                    protocol['policy'],'normalized',budget,{})
        return budget,lock,score({'full':held,'average':held})
    live,locks,cells = exercise(None)
    assert live.counts=={'formula':3,'replica.formula':5}
    monkeypatch.setattr(transfer.pred.comp.FORMULA,'fit',lambda *args:pytest.fail('refit during replay'))
    replay,again,streams=exercise(live.entries)
    assert locks==again and replay.entries==live.entries
    for key in cells:
        for col in cells[key]:
            np.testing.assert_array_equal(cells[key][col],streams[key][col])


def test_policy_receipt_must_precede_outer_join_and_replay(tmp_path,monkeypatch):
    protocol=op.reg.protocol()
    protocol['endpoints']['uncertainty']['replicates']=4
    monkeypatch.setattr(op.reg,'protocol',lambda:protocol)
    monkeypatch.setattr(op.reg,'ROOT',tmp_path)
    y,ids,f=sample()
    fold=np.tile(np.arange(5),len(y)//5)
    arrays=dict(y=y,row_id=np.arange(len(y)),outer_fold=fold)
    full=dict(metrics={},paired_ap={})
    for arm in op.n.UPSTREAMS:
        for name in ['formula','linear','meta']+(['normalized'] if arm=='glass' else []):
            full['metrics'][arm+'.'+name]=dict(probability_by_fold=[False]*5,folds=[{}]*5,pooled={'recall':1.})
            for k in range(5):
                for c,v in f.items():
                    arrays[f'{arm}.{k}.{name}.outer.{c}']=v[fold==k]
    for label in ('glass.linear / glass.formula','glass.normalized / glass.formula','blackbox.linear / blackbox.meta'):
        full['paired_ap'][label]=dict(role='primary AP',interval=[0,0],benefit=0,sd=0)
    def inner(run,arm,k,**kwargs):
        at=fold!=k
        local={f'inner_label.{k}':y[at],f'inner_row.{k}':arrays['row_id'][at],f'inner_fold.{k}':ids[at]}
        locks={}
        for key in full['metrics']:
            a,name=key.split('.')
            if a!=arm:
                continue
            locks[name]=dict(inner_key=name+'.inner',cut=None if name in ('formula','normalized') else .5,
                             disposition='eligible',probability=False)
            local.update({f'{arm}.{k}.{name}.inner.{c}':v[at] for c,v in f.items()})
        return locks,local
    def outer(run):
        [p]=tmp_path.glob('*/operating_locks.json')
        assert len(op.records.read_run_record(p.parent.name,'operating_locks',root=tmp_path)['partitions'])==10
        return {},arrays
    monkeypatch.setattr(op,'parents',lambda:full)
    monkeypatch.setattr(op.predictive,'fitting_local',inner)
    monkeypatch.setattr(op.predictive,'load',outer)
    monkeypatch.setattr(transfer,'inventory',lambda:({},{}))
    run=op.run_policy()
    handoff = op.records.read_run_record(run,'operating_handoff',root=tmp_path)
    for arm,result in handoff['transfer'].items():
        assert result['additional_fits']==0 and result['native']['freeze']=='unresolved'
    assert op.run_policy(run)==run
    path=tmp_path/run/'operating_locks.json'
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(op.records.RecordError):
        op.run_policy(run)


def test_conditional_linear_transfer_rebuild_and_fit_free_replay(monkeypatch):
    from tests.feature_research.test_pr43_stage4_nested import _table
    t = _table(n=2000)
    t['y'] = np.tile([0,1],len(t)//2)
    t['stage1_proba'] = t['stage3_proba'] = t['router_base_rate'] = t['router_score'] = .5
    t['route'] = 'uncertain'
    train = t.iloc[:1500].copy()
    train['stage3_fold'] = op.n.FoldPlan.build(train.y,5,42).fold_id
    host = t.iloc[1500:].drop(columns='y')
    protocol = op.reg.protocol()
    def prepare(entries):
        budget = transfer.TransferBudget(protocol,entries)
        locks,score = transfer.prepare('linear',train,{},protocol['policy'],
                                       transfer.pred.spec_name(transfer.pred.BASE),budget,{'status':'not met'})
        return budget,locks,score({'full':host,'average':host})
    live,locks,cells = prepare(None)
    assert cells and len(locks['local'])==5 and live.counts['replica.ridge']==5
    monkeypatch.setattr(transfer.pred.linear,'ridge',lambda *a:pytest.fail('unexpected replay fit'))
    replay,again,scores = prepare(live.entries)
    assert live.counts==replay.counts and locks==again
    for mode in cells:
        np.testing.assert_array_equal(scores[mode]['ranking'],cells[mode]['ranking'])


@pytest.mark.parametrize('fit_error',[False,True])
def test_transfer_receipts_precede_scoring_and_replay(tmp_path,monkeypatch,fit_error):
    from tests.feature_research.test_pr43_stage4_nested import _table

    train = _table(1200)
    y,_,frame = sample()
    protocol = op.reg.protocol()
    arms = {'glass':['normalized'],'blackbox':['linear']}
    pool = dict(class_cut=None,confidence='winning vote',cut=0.,prescription=1.)
    partitions,folds,history = {},{},{}
    for arm,(name,) in arms.items():
        history[arm] = dict(ledger={},content_sha256=arm,split=dict(holdout_ids='ids'))
        for j in range(5):
            tag = f'{arm}.{j}'
            folds[tag] = dict(locks={name:dict(selected=name)})
            partitions[tag] = {name:dict(selected=dict(pool,prescription=.5 if j else 1.))}
    monkeypatch.setattr(op.reg,'ROOT',tmp_path)
    run = op.records.start_run(commit=4,seeds={},root=tmp_path)
    def authenticated():
        for arm in arms:
            record = op.records.read_run_record(run.run_id,'transfer_lock_'+arm,root=tmp_path)
            if fit_error:
                assert record['fits']['formula/0']['error_type']=='ValueError'
            else:
                assert len(record['locks']['local'])==5
    def outcomes():
        authenticated()
        return y
    monkeypatch.setattr(transfer,'transfer_split',lambda:(folds,train.y,[],outcomes))
    monkeypatch.setattr(transfer,'frozen_frames',lambda *args:(train,{}))
    monkeypatch.setattr(op,'stratified_row_weights',lambda *args:[np.ones(len(y))]*3)
    def fit():
        if fit_error:
            raise ValueError('numerical fitting failure')
        return dict(coefficient=1)
    def prepare(name,train,historical,policy,spec,budget,gate):
        model = budget.fit('formula','0',fit)
        def score(hosts):
            authenticated()
            return {key:frame for key in ('average.full','full.full','average.average','full.average')}
        return dict(pool=pool,full_class_cut=None,local=[pool]*5,full_model=model,predictive_spec=spec),score
    monkeypatch.setattr(transfer,'prepare',prepare)
    args = (arms,history,protocol,dict(partitions=partitions))
    live = transfer.sensitivity(run,*args)
    for arm,result in live.items():
        assert result['native']['freeze']=='unresolved'
        if fit_error:
            assert result['status']=='inconclusive' and result['reason']=='numerical fitting failure'
        else:
            assert result['status']=='cleared for matched specification only'
            assert result['scope']['matched_outer_folds']==[0]
            assert result['scope']['operating_spec']['prescription']==1.
    op.records.write_run_record(run,'operating_handoff',dict(transfer=live))
    def fit():
        pytest.fail('fit during replay')
    replay = transfer.sensitivity(run.run_id,*args,prior=run.run_id)
    assert op.records.content_digest(live)==op.records.content_digest(replay)
    path = run.folder/'transfer_lock_blackbox.json'
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(op.records.RecordError):
        transfer.sensitivity(run.run_id,*args,prior=run.run_id)
