import json
from pathlib import Path
import numpy as np,pandas as pd,anndata as ad
import pytest
from field.data_preprocessing.cluster_review import VisionReviewConfig,prepare_cluster_review,review_cluster_pairs,apply_cluster_review,_shape,_validate_decision

@pytest.fixture
def packets(tmp_path):
 paths=[]
 for side,n in [('a',45),('b',50)]:
  xy=np.column_stack((np.arange(n)%10,np.arange(n)//10)).astype(float)
  lab=['iter00_c0']*(n-5)+['iter01_c0']*4+['other']
  obs=pd.DataFrame(dict(final_label=lab,final_cluster=lab,three_sample_filter_status=['stable']*(n-1)+['other']),index=[f'{side}{i}' for i in range(n)])
  a=ad.AnnData(np.ones((n,2)),obs=obs);a.obsm['spatial']=xy;a.layers['counts']=a.X.copy();p=tmp_path/f'{side}.h5ad';a.write_h5ad(p);paths.append(p)
 return prepare_cluster_review(*paths,tmp_path/'packets',pair_id='pair')

def decision(label='label1',confidence=.95):
 return dict(cluster_id='iter00_c0',label=label,confidence=confidence,reason='The cluster is spatially contiguous and contains enough cells.',morphology_score=.8,coherence_score=.8,abundance_score=.7)

def test_geometry():
 roi=np.array([[0,0],[1,0],[2,0],[20,0]],dtype=float)
 s=_shape(roi,roi);assert s['component_count']==2;assert s['largest_component_fraction']==.75
 assert _shape(roi[:0],roi)['n_cells']==0

@pytest.mark.parametrize('url',['https://user:secret@test/v1','https://test/v1?key=secret','file:///tmp/x'])
def test_unsafe_config(url):
 with pytest.raises(ValueError):VisionReviewConfig(url,'model')

@pytest.mark.parametrize('bad',[float('nan'),True,1.1,-.1])
def test_invalid_confidence(bad):
 with pytest.raises(ValueError):_validate_decision(decision(confidence=bad),'iter00_c0')

def test_offline_review_apply_and_resume(packets,tmp_path):
 config=VisionReviewConfig('https://example.invalid/v1','vision',require_human_approval=False)
 calls=[]
 def transport(*args):calls.append(1);return decision()
 out=tmp_path/'review';r=review_cluster_pairs(packets,out,config,transport=transport)
 assert r['complete'];assert len(calls)==1
 assert r['decisions'][1]['effective_label']=='label2'
 review_cluster_pairs(packets,out,config,transport=lambda *a:pytest.fail('cached call repeated'))
 paths=apply_cluster_review(packets,out,tmp_path/'labeled')
 for p in paths:
  a=ad.read_h5ad(p);assert a.obs.auto_training_label.iloc[-1]=='label2';assert a.obs.single_unit_train_eligible.sum()==a.n_obs-5
  assert np.array_equal(a.X,np.ones(a.shape))
 with pytest.raises(FileExistsError):apply_cluster_review(packets,out,tmp_path/'labeled')


def test_low_confidence_and_failure(packets,tmp_path):
 cfg=VisionReviewConfig('https://example.invalid/v1','model',require_human_approval=False)
 r=review_cluster_pairs(packets,tmp_path/'low',cfg,transport=lambda *a:decision(confidence=.4))
 assert all(d['effective_label']=='label2' for d in r['decisions'])
 r=review_cluster_pairs(packets,tmp_path/'bad',cfg,transport=lambda *a:dict(cluster_id='wrong'))
 assert not r['complete'];assert not (tmp_path/'bad/automatic_label_rules.json').exists()
 with pytest.raises(FileNotFoundError):apply_cluster_review(packets,tmp_path/'bad',tmp_path/'never')


def test_mutation_and_config_mismatch(packets,tmp_path):
 cfg=VisionReviewConfig('https://example.invalid/v1','model',require_human_approval=False)
 out=tmp_path/'review';review_cluster_pairs(packets,out,cfg,transport=lambda *a:decision())
 with pytest.raises(ValueError):review_cluster_pairs(packets,out,VisionReviewConfig('https://example.invalid/v1','other'))
 manifest=json.loads(packets.read_text());source=Path(manifest['source']);source.touch()
 with pytest.raises(ValueError,match='changed'):apply_cluster_review(packets,out,tmp_path/'new')


def test_http_payload_and_secret_not_persisted(tmp_path,monkeypatch):
 from field.data_preprocessing import cluster_review as m
 import io
 image=tmp_path/'image.png';image.write_bytes(b'fake png')
 monkeypatch.setenv('SPATIALT_VISION_API_KEY','test-secret-never-log')
 captured=[]
 def fake_open(request,timeout):
  captured.append(json.loads(request.data))
  assert request.get_header('Authorization')=='Bearer test-secret-never-log'
  assert request.full_url=='https://example.invalid/v1/chat/completions'
  return io.StringIO(json.dumps({'choices':[{'message':{'content':json.dumps(decision())}}]}))
 monkeypatch.setattr(m,'urlopen',fake_open)
 result=m._call_vision(VisionReviewConfig('https://example.invalid/v1','model',require_human_approval=False),'prompt',{'cluster_id':'iter00_c0'},image)
 assert result['label']=='label1'
 assert 'test-secret-never-log' not in json.dumps(captured)
 assert captured[0]['messages'][1]['content'][1]['image_url']['url'].startswith('data:image/png;base64,')


def test_batch_all_or_none(packets,tmp_path,monkeypatch):
 from field.data_preprocessing import cluster_review as m
 monkeypatch.setenv('SPATIALT_VISION_API_KEY','fake')
 monkeypatch.setattr(m,'_call_vision',lambda *args:dict(cluster_id='wrong'))
 report=m.review_cluster_batch([packets],tmp_path/'batch',VisionReviewConfig('https://example.invalid/v1','model',require_human_approval=False),apply_labels=True)
 assert not report['complete'];assert not list((tmp_path/'batch').glob('*/labeled'))


def test_manifest_mutation_blocks_apply(packets,tmp_path):
 cfg=VisionReviewConfig('https://example.invalid/v1','model',require_human_approval=False);out=tmp_path/'review'
 review_cluster_pairs(packets,out,cfg,transport=lambda *args:decision())
 obj=json.loads(packets.read_text());obj['pair_id']='tampered';packets.write_text(json.dumps(obj))
 with pytest.raises(ValueError):apply_cluster_review(packets,out,tmp_path/'new')


def test_batch_end_to_end_units(packets,tmp_path,monkeypatch):
 from field.data_preprocessing import cluster_review as m
 monkeypatch.setenv('SPATIALT_VISION_API_KEY','fake')
 monkeypatch.setattr(m,'_call_vision',lambda *args:decision())
 cfg=VisionReviewConfig('https://example.invalid/v1','model',require_human_approval=False);out=tmp_path/'batch'
 result=m.review_cluster_batch([packets],out,cfg,apply_labels=True,augment=True)
 assert result['complete'] and result['labels_applied']
 assert result['pairs'][0]['units_status']=='complete'
 assert (out/'pair/units/COMPLETE.json').exists()
 from field.data_preprocessing import validate_training_units
 units=validate_training_units(out/'pair/units')
 whole=units.loc[units.unit_level.eq('whole')].iloc[0]
 assert whole.unit_id=='pair::whole::roi' and whole.n_T1==45 and whole.n_T2==50
 assert units.attrs['metadata']['selection_policy']=='single_reviewed_grid_stable_whole_qc_v2'
 result2=m.review_cluster_batch([packets],out,cfg,apply_labels=True,augment=True)
 assert result2['complete']


def test_custom_prompt_apply(packets,tmp_path):
 cfg=VisionReviewConfig('https://example.invalid/v1','model',require_human_approval=False)
 prompt=tmp_path/'custom.txt';prompt.write_text('custom version')
 out=tmp_path/'custom_review'
 review_cluster_pairs(packets,out,cfg,prompt_path=prompt,transport=lambda *args:decision())
 assert len(apply_cluster_review(packets,out,tmp_path/'custom_labels'))==2


def test_default_human_gate_and_override(packets,tmp_path):
 from field.data_preprocessing.cluster_review import approve_cluster_review
 cfg=VisionReviewConfig('https://example.invalid/v1','model')
 out=tmp_path/'human';review_cluster_pairs(packets,out,cfg,transport=lambda *a:decision())
 assert not json.loads((out/'automatic_label_rules.json').read_text())['approved']
 with pytest.raises(ValueError,match='Human approval'):apply_cluster_review(packets,out,tmp_path/'blocked')
 approve_cluster_review(out,reviewer='test-user',label2_clusters=['iter00_c0','iter01_c0'],note='test override')
 paths=apply_cluster_review(packets,out,tmp_path/'approved')
 assert not ad.read_h5ad(paths[0]).obs.single_unit_train_eligible.any()
 review_cluster_pairs(packets,out,cfg,transport=lambda *a:pytest.fail('cached'))
 assert json.loads((out/'automatic_label_rules.json').read_text())['approved']


def test_all_label2_review_still_builds_whole_roi_units(packets,tmp_path,monkeypatch):
 from field.data_preprocessing import cluster_review as m,validate_training_units
 monkeypatch.setattr(m,'_call_vision',lambda *args:pytest.fail('Minimum-cell rule needs no API request'))
 cfg=VisionReviewConfig('https://example.invalid/v1','model',require_human_approval=False,min_cells_per_side=1000)
 out=tmp_path/'all_label2_batch'
 result=m.review_cluster_batch([packets],out,cfg,apply_labels=True,augment=True)
 assert result['complete'] and result['labels_applied']
 assert result['pairs'][0]['units_status']=='complete'
 units=validate_training_units(out/'pair/units')
 assert not units.unit_level.eq('single').any()
 assert not units.available_levels.str.split(';').map(lambda levels:'single' in levels).any()
 whole=units.loc[units.unit_level.eq('whole')].iloc[0]
 assert whole.n_T1==45 and whole.n_T2==50
 with np.load(whole.membership_file,allow_pickle=False) as membership:
  assert 'a44' in membership['source_obs_names']
  assert 'b49' in membership['target_obs_names']
