import os,sys
from pathlib import Path
import pytest
from src.doubles.selfplay.owned_host_v3 import run_owned
from src.doubles.selfplay.diverse_host import storage_bytes
from src.doubles.selfplay.restricted_capability import ROOT

pytestmark=pytest.mark.skipif(os.name!='nt',reason='Real short Windows workload')


def test_final_interval_storage_growth_cannot_pass(tmp_path):
    assert tmp_path.is_relative_to(ROOT/'tmp')
    payload=tmp_path/'payload';payload.mkdir()
    code=f'from pathlib import Path;Path({str(payload/"large.bin")!r}).write_bytes(b"x"*(512*1024))'
    r=run_owned([sys.executable,'-c',code],tmp_path/'capture',
        {'wall_seconds':15,'cpu_seconds':30,'rss_bytes':2**30,'output_bytes':128*1024},[payload],sample_seconds=.05)
    assert r['resource_violation']=='storage' and not r['normal_completion']
    assert r['final_output_bytes_including_command']==512*1024
    assert r['post_cleanup_job_empty_confirmed'] and r['power_released']


def test_final_resource_and_command_receipts_count_toward_cap(tmp_path,monkeypatch):
    assert tmp_path.is_relative_to(ROOT/'tmp')
    from src.doubles.selfplay import owned_host_v3 as host
    original=host.write_json
    def large_resource_receipt(path,value):
        # Deterministic proxy for a long session's durable sample/lifecycle log.
        if path.name=='resources.json':value=dict(value,test_fixture_receipt_padding='x'*(32*1024))
        original(path,value)
    monkeypatch.setattr(host,'write_json',large_resource_receipt)
    r=run_owned([sys.executable,'-c','import time;time.sleep(.2)'],tmp_path/'capture',
        {'wall_seconds':15,'cpu_seconds':30,'rss_bytes':2**30,'output_bytes':16*1024},[tmp_path],sample_seconds=.01)
    assert r['resource_violation']=='storage' and not r['normal_completion']
    assert r['final_output_bytes_including_command']==storage_bytes([tmp_path])
    assert r['final_output_bytes_including_command']>r['storage_before_command_bytes']
    assert r['post_cleanup_job_empty_confirmed'] and r['power_released']


def test_overlapping_scope_uses_same_byte_count_as_storage_reader(tmp_path):
    assert tmp_path.is_relative_to(ROOT/'tmp')
    folder=tmp_path/'capture';roots=[tmp_path,folder]
    r=run_owned([sys.executable,'-c','pass'],folder,
        {'wall_seconds':15,'cpu_seconds':30,'rss_bytes':2**30,'output_bytes':2**28},roots,sample_seconds=.05)
    assert r['normal_completion']
    assert r['final_output_bytes_including_command']==storage_bytes(roots)
