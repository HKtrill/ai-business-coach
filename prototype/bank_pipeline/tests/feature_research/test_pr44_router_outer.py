"""Step 5B.1 uses independent, locked producers and accounts for every attempt."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from feature_research import router_outer as outer
from tests.support import stage2_crossfit_world as world
from tests.support.rf_router_world import serial_forests


@pytest.mark.parametrize("arm", outer.r4.ARMS)
def test_locked_worker_on_training_fixture(tmp_path, monkeypatch, arm):
    ts = world.synthetic_train_side()
    x, y, target = ts.fold_rows(0)
    cfg = replace(world.make_settings(), feature_pathway="fold_label_excluded")
    monkeypatch.setattr(outer.runner, "primary_settings", lambda pathway: cfg)
    world.wired(monkeypatch, world.wired_glass_class())
    run = outer.records.start_run(commit=5, seeds={}, root=tmp_path)
    outer.records.write_run_record(run, "plan", {})
    start = dict(lock=dict(outer=0,contract=outer.r4.r3.bc.FROZEN_BINNING_SHA256,glass="unrestricted",
                           rf="PR35 reference",combined=False,settings_sha256=outer.records.content_digest(outer.runner.settings_record(cfg))),
                 split_fp=ts.router_split_fingerprint, limits=outer.cost_limits(arm),
                 fit_fp=outer.r4.r3.label_fingerprint(x.index,y),eval_ids=list(target.index))
    with serial_forests():
        outer.fit_worker(run,"fold",arm,0,x,y,target,start)
    fit = outer.records.read_run_record(run.run_id,"fold_fit",root=tmp_path)
    assert fit["status"]["accepted"] and fit["cost"]["fits"] == 1
    path = run.folder/"fold.npz"
    assert outer.sha256_file(path) == fit["streams"]
    with np.load(path,allow_pickle=False) as stream:
        np.testing.assert_array_equal(stream["row"],target.index)
        np.testing.assert_array_equal(stream["router_base_rate"],y.mean())
        if arm == "glass":
            assert stream["matches"].shape == (2*len(fit["rules"]),len(target))
    with pytest.raises(ValueError,match="boundary"):
        outer.fit_worker(run,"bad",arm,0,x,y,x,start)


def test_alias_does_not_override_pooled_guard_or_missing_support():
    cfg = world.make_settings()
    policy = outer.reg.policy()
    policy["uncertainty"]["replicates"] = 4
    y = np.tile([0,1],100)
    frame = pd.DataFrame(dict(y=y,fold=np.repeat(np.arange(5),40),
                              route=np.where(y,"pass2","pass1")))
    def endpoint():
        return outer.summarize(frame,cfg.contract,policy)["endpoints"]["pass1"]
    assert endpoint()["paired_interval"] == [0.,0.]
    assert endpoint()["disposition"] == "comparable"
    frame["route"] = np.where(y,"pass1","pass2")
    assert endpoint()["disposition"] == "rejected"
    frame["route"] = "uncertain"
    frame = frame.iloc[1:]
    assert endpoint()["paired_interval"] is None
    assert endpoint()["disposition"] == "inconclusive"


def test_reservation_charges_parent_and_prior_outer_work():
    policy = outer.reg.policy()["budgets"]
    prior = dict(binding=dict(prior_cost={k:dict(policy=v) for k,v in policy.items()}),
                 costs=outer.r4.empty_costs(),seconds=dict(blackbox=800))
    prior["costs"]["blackbox"].update(complete_fits=10,forest_fits=370)
    used = dict(fits=4,forests=148,seconds=300)
    assert outer.reserve("blackbox",used,prior)["seconds"] == 6100
    for key, value in (("fits",20),("forests",740),("seconds",6400)):
        with pytest.raises(RuntimeError,match="budget"):
            outer.reserve("blackbox",{**used,key:value},prior)


def test_outer_replay_and_tampered_prediction(tmp_path, monkeypatch):
    from types import SimpleNamespace

    ts = world.synthetic_train_side()
    cfg = replace(world.make_settings(),feature_pathway="fold_label_excluded")
    world.wired(monkeypatch,world.wired_glass_class())
    monkeypatch.setattr(outer.reg,"ROOT",tmp_path)
    monkeypatch.setattr(outer.runner,"primary_settings",lambda pathway: cfg)
    policy = outer.reg.policy()
    policy["uncertainty"]["replicates"] = 8
    monkeypatch.setattr(outer.reg,"policy",lambda: policy)
    locks = [dict(outer=i,contract=outer.r4.r3.bc.FROZEN_BINNING_SHA256,glass="unrestricted",
                  rf="PR35 reference",combined=False,settings_sha256=outer.records.content_digest(
                      outer.runner.settings_record(cfg))) for i in range(5)]
    side = outer.r4.r3.bc.BD.stage2_side(ts.X_train,ts.y_train)
    pop = dict(train_label_fingerprint=outer.r4.r3.label_fingerprint(ts.X_train.index,ts.y_train),
               shared_fold_fingerprint=side.fold_fingerprint,router_split_fingerprint=ts.router_split_fingerprint)
    prior = dict(folds=locks,costs=outer.r4.empty_costs(),seconds=dict(glass=0,blackbox=0),
                 binding=dict(prior_cost={k:dict(policy=v) for k,v in policy["budgets"].items()}))
    monkeypatch.setattr(outer,"handoff",lambda **kwargs: (prior,{"population":pop},{}))

    class LocalProcess:
        exitcode = 0

        def __init__(self, target, args):
            self.target, self.args = target,args

        def start(self):
            self.target(*self.args)

        def join(self, timeout):
            pass

        def is_alive(self):
            return False

    monkeypatch.setattr(outer,"get_context",lambda mode: SimpleNamespace(Process=LocalProcess))
    train = SimpleNamespace(X_train=ts.X_train,y_train=ts.y_train,identities=pop)
    with serial_forests():
        path = outer.run(train)
    result = outer.read(path.parent.name)
    assert [result["work"][arm]["fits"] for arm in outer.r4.ARMS] == [5,5]
    with pytest.raises(RuntimeError,match="already started"):
        outer.run(train)
    # Inject discrepancies after the checksum boundary to exercise scientific replay.
    from copy import deepcopy
    frames, _, _ = outer.replay(path.parent.name,prior,{"population":pop},result["labels"],{})
    with monkeypatch.context() as m:
        m.setattr(outer,"replay",lambda *args: (frames,result["work"],result["sources"]))
        for field in ("disposition", "paired_interval", "absolute_coverage_95", "fold_coverage_sd"):
            wrong = deepcopy(result)
            wrong["summaries"]["glass"]["endpoints"]["pass1"][field] = "changed"
            m.setattr(outer,"get",lambda *args: wrong)
            with pytest.raises(ValueError,match="summaries"):
                outer.read(path.parent.name)
        wrong = deepcopy(result)
        wrong["matched_route_counts"]["pass1"]["pass2"] += 1
        with pytest.raises(ValueError,match="matched_route_counts"):
            outer.read(path.parent.name)

    binary = path.parent/"outer_glass4.npz"
    digest = outer.sha256_file(binary)
    with np.load(binary,allow_pickle=False) as data:
        arrays = dict(data)
    arrays["matches"][1,0] ^= True
    np.savez_compressed(binary, **arrays)
    file_hash = outer.sha256_file
    with monkeypatch.context() as m:
        m.setattr(outer,"sha256_file",lambda p: digest if p == binary else file_hash(p))
        with pytest.raises(ValueError,match="first-issued rule order"):
            outer.read(path.parent.name)
    with pytest.raises(ValueError,match="Changed independent stream"):
        outer.read(path.parent.name)

    # Interrupt the parent's wait with only a reservation outstanding.
    interrupted = tmp_path/"interrupted"
    interrupted.mkdir()
    monkeypatch.setattr(outer.reg,"ROOT",interrupted)
    monkeypatch.setattr(LocalProcess,"start",lambda self: None)
    def interrupt_wait(self, timeout):
        raise KeyboardInterrupt
    monkeypatch.setattr(LocalProcess,"join",interrupt_wait)
    with pytest.raises(KeyboardInterrupt):
        outer.run(train)
    start, = interrupted.glob("*/outer_glass0_start.json")
    receipt = outer.get(start.parent.name,"outer_glass0_stop")
    assert receipt["reason"] == "interrupted"
    assert receipt["evidence"][start.name] == outer.sha256_file(start)


def _spawn_probe(run, rows, ready):
    from time import sleep

    # Reach the worker's input gate in a fresh interpreter, before any fit.
    with pytest.raises(ValueError, match="Invalid fit/evaluation boundary"):
        outer.fit_worker(run, "probe", "glass", 0, rows, rows["y"], rows, {})
    ready.set()
    sleep(60)


def test_spawn_worker_and_termination(tmp_path):
    ctx = outer.get_context("spawn")
    run = outer.records.start_run(commit=5, seeds={}, root=tmp_path)
    ready = ctx.Event()
    job = ctx.Process(target=_spawn_probe,args=(run,pd.DataFrame({"y":[0,1]}),ready))
    job.start()
    try:
        assert ready.wait(60), "spawned worker did not reach its input gate"
        outer.terminate(job)
        assert job.exitcode is not None and job.exitcode != 0
    finally:
        if job.is_alive():
            job.kill()
            job.join()
