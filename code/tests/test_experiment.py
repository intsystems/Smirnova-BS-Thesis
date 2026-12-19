import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiment.data import TARGETS, Standardizer, load_npz, split_indices
from experiment.forecast import ccm_selection, smap
from experiment.models import LinearPair, fit_neural
from torch_models.ccm_metrics import CanonicalCCM
from torch_models.pls_ae import PLS_AE


def test_c_eta_matches_coordinate_correlation_and_is_differentiable():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(15, 8)), rng.normal(size=(15, 6))
    d = np.linalg.norm(x[:-1] - x[-1], axis=1)
    w = np.exp(-d / 0.7); w /= w.sum()
    expected = np.corrcoef(w @ y[:-1], y[-1])[0, 1]
    tx, ty = torch.tensor(x, requires_grad=True), torch.tensor(y, requires_grad=True)
    actual = CanonicalCCM(0.7)(tx, ty)
    np.testing.assert_allclose(actual.detach(), expected, atol=1e-12)
    actual.backward()
    assert torch.isfinite(tx.grad).all() and torch.isfinite(ty.grad).all()
    assert tx.grad.abs().sum() > 0 and ty.grad.abs().sum() > 0


def test_zero_covariance_has_correct_derivative():
    x = torch.tensor([1., 0., -1.], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1., -2., 1.], dtype=torch.float64)
    score = CanonicalCCM.pearson_corr_coef(x, y)
    assert score.item() == 0
    score.backward()
    torch.testing.assert_close(x.grad, y / (x.detach().norm() * y.norm()))


def test_constant_vector_zero_score_and_finite_gradient():
    x = torch.ones(6, requires_grad=True)
    y = torch.arange(6.)
    score = CanonicalCCM.pearson_corr_coef(x, y)
    assert score.item() == 0
    score.backward()
    assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad) == 0


def test_covariance_loss_matches_manuscript():
    rng = np.random.default_rng(3)
    t, u = rng.normal(size=(19, 3)), rng.normal(size=(19, 3))
    c = np.trace((t - t.mean(0)).T @ (u - u.mean(0))) / (3 * np.sqrt(19))
    expected = np.exp(-c*c/2) / np.sqrt(2*np.pi)
    actual = PLS_AE.calc_consistency_loss(torch.tensor(t), torch.tensor(u))
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_smap_uses_observed_past_and_correct_horizon():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(120, 3)); y = np.zeros((120, 2))
    for i in range(119):
        y[i+1] = 0.7 * y[i] + x[i, 0] * np.array([0.2, -0.3]) - 0.4
    library, queries = np.arange(60), np.array([70, 71, 72])
    pred, _ = smap(x, y, library, queries, 2.0)
    np.testing.assert_allclose(pred, y[queries+1], atol=1e-10)
    changed_x, changed_y = x.copy(), y.copy()
    changed_x[71:], changed_y[71:] = 1e9, -1e9
    same, _ = smap(changed_x, changed_y, library, [70], 2.0)
    np.testing.assert_allclose(same[0], pred[0], atol=1e-12)
    with pytest.raises(ValueError, match="not yet observed"):
        smap(x, y, [70], [70], 2.0)


@pytest.mark.parametrize("sensor_dimension", [5, 6])
@pytest.mark.parametrize("video_dimension", [0, 3])
def test_smap_predicts_cross_channel_dynamics(sensor_dimension, video_dimension):
    rng = np.random.default_rng(20)
    video = rng.normal(size=(120, video_dimension))
    sensors = np.zeros((120, sensor_dimension))
    sensors[0] = rng.normal(size=sensor_dimension)
    video_weights = rng.normal(size=(video_dimension, sensor_dimension)) * 0.1
    for time in range(119):
        sensors[time + 1] = 0.97 * np.roll(sensors[time], 1) + video[time] @ video_weights
    queries = np.array([80, 90, 100])
    prediction, _ = smap(video, sensors, np.arange(60), queries, 2.0)
    np.testing.assert_allclose(prediction, sensors[queries + 1], atol=1e-10)
    # Channel 1 at query time must influence the next value of channel 2.
    changed = sensors.copy()
    changed[80, 1] += 2.0
    changed_prediction, _ = smap(video, changed, np.arange(60), [80], 2.0)
    np.testing.assert_allclose(changed_prediction[0, 2] - prediction[0, 2], 1.94, atol=1e-10)


def test_standardizer_uses_only_fitted_rows_and_roundtrips_units():
    scaler = Standardizer().fit(np.array([[1.,2.],[3.,4.]]))
    np.testing.assert_array_equal(scaler.mean, [2.,3.])
    np.testing.assert_array_equal(scaler.transform(np.array([[101.,102.]])), [[99.,99.]])
    values = np.array([[1.,2.],[101.,102.]])
    np.testing.assert_allclose(scaler.inverse(scaler.transform(values)), values)


def test_split_has_no_test_targets_in_training_library():
    valid = np.ones(100, dtype=bool); valid[30] = False
    split = split_indices(valid, 0.6, 0.2)
    assert split['library'].max()+1 < split['train_end']
    assert (split['val']+1).min() == 60 and (split['val']+1).max() == 79
    assert (split['test']+1).min() == 80
    assert 29 not in split['library'] and 30 not in split['library']


@pytest.mark.parametrize('method',['pls','cca'])
def test_linear_transform_and_decoder_are_consistent(method):
    rng = np.random.default_rng(5)
    latent = rng.normal(size=(100,3))
    x = latent @ rng.normal(size=(3,8))
    y = latent @ rng.normal(size=(3,6))
    model = LinearPair(method,3).fit(x[:60],y[:60])
    _, u = model.transform(x,y)
    np.testing.assert_allclose(model.decode(u),y,atol=1e-5)


def test_ccm_selector_does_not_see_validation_or_test():
    rng = np.random.default_rng(6)
    x, y = rng.normal(size=(100,8)), rng.normal(size=(100,6))
    selected, scores = ccm_selection(x,y,60,np.ones(100,bool),3)
    x[60:], y[60:] = 1e5, -1e5
    selected2, scores2 = ccm_selection(x,y,60,np.ones(100,bool),3)
    np.testing.assert_array_equal(selected,selected2)
    np.testing.assert_array_equal(scores,scores2)


def test_neural_training_does_not_use_test_for_selection(tmp_path):
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(80,8)), rng.normal(size=(80,6))
    split = split_indices(np.ones(80,bool),.6,.2)
    cfg = json.loads((Path(__file__).resolve().parents[1]/'configs/test_1_imu_hand.json').read_text())
    tr = dict(cfg['training'], epochs=1, theta_grid=[0.0])
    selections=[]; states=[]
    for i in range(2):
        out=tmp_path/str(i);out.mkdir()
        model, selection, _ = fit_neural(x,y,split,3,0,1.,tr,torch.device('cpu'),out)
        selections.append(selection)
        states.append({k:v.clone() for k,v in model.x_autoenc.state_dict().items()})
        x[split['val_end']:],y[split['val_end']:] = 999., -999.
    assert selections[0] == selections[1]
    for key in states[0]:
        torch.testing.assert_close(states[0][key],states[1][key],rtol=0,atol=0)


def test_cli_selects_grid_and_saves_common_test_targets(tmp_path, monkeypatch):
    import csv
    import run_experiments
    rng = np.random.default_rng(9)
    x, y = rng.normal(size=(80,8)), rng.normal(size=(80,6))
    source = tmp_path/'external.npz'
    np.savez(source,x=x,y=y,time=np.arange(80)/30,valid=np.ones(80,bool),
             metadata=json.dumps({'target_columns':TARGETS,'synchronization_verified':True}))
    config = json.loads((Path(__file__).resolve().parents[1]/'configs/test_1_imu_hand.json').read_text())
    config.update(k_grid=[3,4,5],theta_grid=[0.0],
                  methods=['persistence','sensor_smap','raw_smap','pls','cca','ccm','pls_ae','pls_ccm'])
    config['training']['epochs']=1
    cfg=tmp_path/'config.json'; cfg.write_text(json.dumps(config))
    output=tmp_path/'results'
    monkeypatch.setattr('sys.argv',['run_experiments.py','run','--npz',str(source),
                        '--config',str(cfg),'--output',str(output)])
    run_experiments.main()
    with (output/'metrics.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==8 and {r['method'] for r in rows}==set(config['methods'])
    assert len(json.loads((output/'aggregate.json').read_text()))==8
    protocol = json.loads((output/'protocol.json').read_text())
    assert protocol['scope'] == 'single_continuous_recording' and protocol['subject_disjoint'] is False
    assert protocol['smap_state'] == 'video_features_plus_all_current_sensor_or_latent_coordinates'
    for row in rows:
        if row['method'] == 'sensor_smap':
            assert int(row['smap_state_dimension']) == 6
        elif row['method'] == 'raw_smap':
            assert int(row['smap_state_dimension']) == 14  # 8 video + 6 sensor coordinates
        elif row['method'] in ['pls', 'cca', 'pls_ae', 'pls_ccm']:
            assert int(row['smap_state_dimension']) == 2 * int(row['k'])
    for method in config['methods']:
        with np.load(output/'external'/f'{method}_seed0_predictions.npz') as p:
            np.testing.assert_array_equal(p['target_rows'], np.arange(64,80))
            np.testing.assert_allclose(p['truth'], y[64:])
            assert p['prediction'].shape==(16,6) and np.isfinite(p['prediction']).all()
    selections=json.loads((output/'external/pls_ccm_seed0_validation.json').read_text())
    assert {v['k'] for v in selections}=={3,4,5}


def write_series(path, **changes):
    metadata = {'target_columns':TARGETS,'synchronization_verified':True,
                'source':'synthetic verification data'}
    metadata.update(changes.pop('metadata', {}))
    arrays = dict(x=np.ones((80,8)), y=np.ones((80,6)), time=np.arange(80)/30,
                  valid=np.ones(80,bool), metadata=json.dumps(metadata))
    arrays.update(changes)
    np.savez(path, **arrays)


@pytest.mark.parametrize('changes,message', [
    ({'metadata':{'synchronization_verified':'false'}}, 'JSON boolean'),
    ({'metadata':{'target_columns':list(reversed(TARGETS))}}, 'target order'),
    ({'time':np.zeros(80)}, 'strictly increasing'),
    ({'valid':np.ones(80,dtype=int)}, 'boolean array'),
    ({'y':np.ones((80,3))}, 'y\\[N,6\\]'),
])
def test_npz_rejects_ambiguous_or_invalid_inputs(tmp_path, changes, message):
    path=tmp_path/'input.npz'
    write_series(path, **changes)
    with pytest.raises(ValueError, match=message):
        load_npz(path)


def test_nonfinite_observations_do_not_create_cross_gap_transitions(tmp_path):
    x=np.ones((80,8)); x[30,0]=np.nan
    path=tmp_path/'input.npz'
    write_series(path,x=x)
    series=load_npz(path)
    split=split_indices(series.valid,.6,.2)
    assert not series.valid[30]
    assert 29 not in split['library'] and 30 not in split['library']


def test_cli_requires_explicit_input(monkeypatch):
    import run_experiments
    monkeypatch.setattr('sys.argv',['run_experiments.py','run','--output','unused'])
    with pytest.raises(SystemExit) as exc:
        run_experiments.main()
    assert exc.value.code == 2


def test_unverified_timing_audit_fails_and_run_does_not_start(tmp_path, monkeypatch):
    import run_experiments
    path=tmp_path/'unverified.npz'
    write_series(path,metadata={'synchronization_verified':False})
    for command in ['audit','run']:
        out=tmp_path/command
        monkeypatch.setattr('sys.argv',['run_experiments.py',command,'--npz',str(path),'--output',str(out)])
        with pytest.raises(SystemExit):
            run_experiments.main()
        if command=='audit':
            report=json.loads((out/'data_audit.json').read_text())[0]
            assert not report['ready_for_single_recording_run']
            assert 'Synchronization' in report['issues'][0]
        else:
            assert not out.exists()
