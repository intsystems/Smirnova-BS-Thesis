import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat

from experiment.data import TARGETS, load_npz
from microtest import ARM_JOINTS, assemble_npz
import microtest
import run_experiments


def test_download_retries_network_failure_and_rejects_corrupt_content(tmp_path, monkeypatch):
    payload = b'expected upstream content'
    responses = [OSError('connection interrupted'), b'error page', payload]

    def request(*args, **kwargs):
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return io.BytesIO(response)

    monkeypatch.setattr(microtest, 'urlopen', request)
    monkeypatch.setattr(microtest.time, 'sleep', lambda _: None)
    target = tmp_path / 'model.pth'
    sha = hashlib.sha256(payload).hexdigest()
    microtest.download_checked('https://example.org/model', target, sha)
    assert target.read_bytes() == payload
    assert not target.with_name('model.pth.partial').exists()
    # An existing verified file must not initiate another network request.
    microtest.download_checked('https://example.org/model', target, sha)
    assert not responses


def test_nominal_alignment_uses_only_past_samples_and_preserves_missing_frames(tmp_path):
    video = tmp_path / 'a11_s6_t3_color.avi'
    video.write_bytes(b'fixture only: decoder is not called by this test')
    inertial = tmp_path / 'a11_s6_t3_inertial.mat'
    raw = np.arange(278*6, dtype=float).reshape(278, 6)
    savemat(inertial, {'d_iner': raw})
    points, scores = np.full((83, 17, 2), 100.), np.ones((83, 17))
    scores[30, ARM_JOINTS[0]] = 0.01
    prepared, valid = assemble_npz(video, inertial, tmp_path, points, scores,
                                   15., 640, 480, .2, [200, 40, 450, 470])
    series = load_npz(prepared)
    with np.load(prepared) as data:
        indices = data['imu_rows']
    assert len(series.x) == 83 and not valid[30] and valid[31]
    assert series.x.shape == (83, 12)
    assert np.all(indices/50 <= series.time + 1e-12)
    np.testing.assert_allclose(series.y, raw[indices][:, [2, 1, 0, 5, 4, 3]])
    assert series.report['synchronization_verified'] is False
    assert series.report['alignment']['interpolation'] is False


def test_microtest_is_explicit_and_does_not_disable_dimension_validation(tmp_path):
    source = tmp_path / 'unverified.npz'
    np.savez(source, x=np.ones((80, 8)), y=np.ones((80, 6)), time=np.arange(80)/15,
             valid=np.ones(80, bool), metadata=json.dumps({
                 'target_columns': TARGETS, 'synchronization_verified': False}))
    series = load_npz(source)
    config = run_experiments.load_config(Path(run_experiments.ROOT) / 'configs/test_1_imu_hand.json')
    assert run_experiments.preflight(series, config)[1]
    assert not run_experiments.preflight(series, config, microtest=True)[1]
    config['k_grid'] = [6]
    assert run_experiments.preflight(series, config, microtest=True)[1]


def test_microtest_outputs_keep_unverified_status(tmp_path, monkeypatch):
    source = tmp_path / 'recording.npz'
    rng = np.random.default_rng(1)
    np.savez(source, x=rng.normal(size=(80, 8)), y=rng.normal(size=(80, 6)),
             time=np.arange(80)/15, valid=np.ones(80, bool), metadata=json.dumps({
                 'target_columns': TARGETS, 'synchronization_verified': False}))
    config = run_experiments.load_config(Path(run_experiments.ROOT) / 'configs/test_1_imu_hand.json')
    config['methods'] = ['persistence']
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    output = tmp_path / 'results'
    monkeypatch.setattr('sys.argv', ['run_experiments.py', 'run', '--npz', str(source),
                                    '--config', str(config_path), '--output', str(output), '--microtest'])
    run_experiments.main()
    protocol = json.loads((output/'protocol.json').read_text())
    assert protocol['synchronization_verified'] is False
    assert protocol['run_purpose'] == 'technical_microtest'
    with (output/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]['status'] == 'microtest_unverified_synchronization'
