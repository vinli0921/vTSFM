"""Exercise both W&B drivers without starting a server or loading a model."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.fixture
def driver(tmp_path):
    scripts = tmp_path / 'benchmarks'
    scripts.mkdir()
    for script in ('wandb_round.sh', 'wandb_phase_b.sh'):
        shutil.copy(Path(__file__).parents[1] / 'benchmarks' / script, scripts)
    for adapter in ('timesfm25', 'toto2', 'moirai2'):
        python = tmp_path / f'.venv-{adapter}/bin/python'
        python.parent.mkdir(parents=True)
        python.write_text("""#!/usr/bin/env bash
echo "${VTSFM_EXPERIMENTAL_TOTO_BLOCKS:-0} ${VTSFM_EXPERIMENTAL_MOIRAI_BLOCKS:-0} $*" >> "$LOG"
if [[ "$2" == benchmarks.engines.run ]]; then exit 11; fi
""")
        python.chmod(0o755)
    data = tmp_path / 'data'
    (data / 'source').mkdir(parents=True)
    (data / 'source/chiller_6.json').touch()
    git = tmp_path / 'git'
    git.write_text('#!/usr/bin/env bash\nif [[ $1 == rev-parse ]]; then echo abcdef123456; fi\n')
    git.chmod(0o755)

    def run(*args, **env):
        settings = dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}', DATA_DIR=str(data),
                        SMOKE='1', GPU='2', RESULTS=str(tmp_path / 'results'), LOG=str(tmp_path / 'calls'),
                        WANDB_MODE='offline', UPLOAD_PYTHON=sys.executable, DRY_RUN='1')
        return subprocess.run(['bash', scripts / 'wandb_round.sh', *args], env={**settings, **env},
                              text=True, capture_output=True)

    return run


def test_phase_a_preserves_failure_and_selects_current_moirai_engine(driver, tmp_path):
    result = driver('phase-a', 'moirai2', PAYLOAD_FORM='base64')
    assert result.returncode == 11 and 'PHASE-A-DONE' not in result.stdout
    calls = (tmp_path / 'calls').read_text()
    assert '--engines fastapi vtsfm-whole vtsfm-moirai-univariate --workloads w1 --rates' in calls
    assert '--requests 100 --gpu 2 --payload-form base64' in calls


def test_phase_b_isolates_block_flags_and_records_revision(driver, tmp_path):
    result = driver('phase-b', 'continuous-batching')
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / 'calls').read_text().splitlines()
    assert len(calls) == 3
    for call, adapter, flags in zip(calls, ['timesfm25', 'toto2', 'moirai2'], ['0 0', '1 0', '0 1']):
        assert call.startswith(f'{flags} -m benchmarks.continuous --adapter {adapter} ')
        assert f'--data-dir {tmp_path}/data ' in call
        assert f'/continuous-batching/{adapter}/round1 --gpu 2 ' in call
    marker = tmp_path / 'results/revision.txt'
    assert marker.read_text().strip() == 'abcdef123456'
    marker.write_text('000000000000')
    assert driver('phase-b', 'continuous-batching').returncode == 2


def test_phase_b_missing_native_archive_is_a_failure(driver):
    result = driver('phase-b', 'timesfm-flip-decode')
    assert result.returncode == 1 and 'failures=1' in result.stdout


def test_phase_b_uses_split_linear_only_for_the_two_timesfm_probes(driver, tmp_path):
    prep = tmp_path / 'results/prep'
    prep.mkdir(parents=True)
    (prep / 'timesfm25-native.json').touch()
    smi = tmp_path / 'nvidia-smi'
    smi.write_text('#!/bin/sh\nexit 0\n')
    smi.chmod(0o755)
    result = driver('phase-b', 'timesfm-flip-decode', 'timesfm-chiller-graph', 'toto-graph')
    assert result.returncode == 0, result.stderr
    direct, http, toto = (tmp_path / 'calls').read_text().splitlines()
    assert 'benchmarks.timesfm_flip_ablation' in direct and '--packed-layout split-linear' in direct
    assert 'benchmarks.timesfm_chiller_graph_http' in http and '--packed-layout split-linear' in http
    assert '--packed-layout' not in toto


def test_upload_rejects_mixed_revisions_before_sdk_init(driver, tmp_path):
    folder = tmp_path / 'results'
    folder.mkdir()
    (folder / 'revision.txt').write_text('abcdef123456')
    (folder / 'manifest.json').write_text('{"source_commit": "123456abcdef"}')
    result = driver('upload-b', folder)
    assert result.returncode != 0 and 'Expected one measured commit' in result.stderr
