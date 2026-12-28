"""Synthetic CPU tests. Training-only cases skip locally only when Albumentations is absent."""
import ast
import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

from src.data import face_crop as faces
from src.data.augmentations import preprocess_for_onnx, preprocess_tta_pair_for_onnx
from src.data.media import sample_video_frames


@pytest.fixture
def image():
    return np.random.default_rng(17).integers(0, 256, (224, 224, 3), dtype=np.uint8)


@pytest.fixture
def training():
    pytest.importorskip("albumentations", reason="Training-only Albumentations is intentionally absent from local inference .venv")
    import torch
    from src.data import augmentations, datasets
    return torch, augmentations, datasets


def detection(x, y, w, h, score=0.8):
    return SimpleNamespace(score=[score], location_data=SimpleNamespace(
        relative_bounding_box=SimpleNamespace(xmin=x, ymin=y, width=w, height=h)))


class FakeDetector:
    def __init__(self, detections=()):
        self.detections = detections
        self.closed = 0
    def process(self, image):
        return SimpleNamespace(detections=self.detections)
    def close(self):
        self.closed += 1


@pytest.mark.parametrize("box,dimensions,expected", [
    ((50,50,150,150),(200,200),(35,35,165,165)),
    ((0,0,20,20),(100,100),(0,0,23,23)),
    ((80,80,100,100),(100,100),(77,77,100,100)),
    ((-10,10,10,30),(100,100),(0,7,13,33)),
    ((100,20,140,60),(200,80),(94,14,146,66)),
    ((0,0,1,1),(1,1),(0,0,1,1)),
])
def test_expansion_examples(box, dimensions, expected):
    assert faces.expand_and_clamp_bbox(*box, *dimensions) == expected


@pytest.mark.parametrize("box", [(120,0,140,20),(-30,0,-1,20),(0,120,20,140),(0,0,0,1),(2,2,1,1)])
def test_invalid_or_outside_boxes(box):
    with pytest.raises(ValueError): faces.expand_and_clamp_bbox(*box,100,100)


@pytest.mark.parametrize("width,height,scale", [(0,100,1.3),(100,-1,1.3),(True,100,1.3),(100,100,0),(100,100,-1),(100,100,float('nan')),(100,100,float('inf'))])
def test_invalid_expansion_parameters(width,height,scale):
    with pytest.raises(ValueError): faces.expand_and_clamp_bbox(10,10,30,30,width,height,scale)


def test_legacy_bounds():
    assert faces.bounds(200,200,(50,50,100,100)) == (35,35,165,165)
    assert faces.bounds(200,200,(0,0,100,100)) == (0,0,115,115)
    assert faces.bounds(200,200,(300,300,10,12)) is None
    assert faces.bounds(200,200,(1,1,-1,2)) is None
    assert faces.bounds(100,100,(1.2,1.2,10,10)) == (0,0,13,13)


def test_crop_largest_confidence_tie_and_functional(monkeypatch, image):
    small=detection(0.05,0.05,0.1,0.1,0.99)
    large=detection(0.25,0.25,0.5,0.5,0.7)
    tie=detection(0.3,0.3,0.5,0.5,0.9)
    invalid=detection(2,2,10,10,1)
    engine=FakeDetector([small,large,tie,invalid])
    monkeypatch.setattr(faces,'_create_mediapipe',lambda *args: engine)
    with faces.FaceCropper(backend='mediapipe') as cropper:
        result=cropper.crop_face(image)
        assert result['face_detected'] and result['confidence']==0.9
        assert result['bbox']==faces.expand_and_clamp_bbox(67.2,67.2,179.2,179.2,224,224)
        assert result['crop_rgb'].shape==(224,224,3) and result['crop_rgb'].dtype==np.uint8
        assert result['crop_rgb'].flags.c_contiguous
        np.testing.assert_array_equal(faces.crop_face(image,cropper),result['crop_rgb'])
        np.testing.assert_array_equal(faces.crop_face(image,engine),result['crop_rgb'])
    assert engine.closed==1
    cropper.close(); assert engine.closed==1
    with pytest.raises(RuntimeError,match='closed'): cropper.crop_face(image)


def test_no_face_does_not_switch_backend(monkeypatch,image):
    engine=FakeDetector()
    monkeypatch.setattr(faces,'_create_mediapipe',lambda *args:engine)
    monkeypatch.setattr(faces,'_create_haar',lambda:pytest.fail('Must not fallback after no-face'))
    with faces.detector() as cropper:
        assert cropper.backend=='mediapipe'
        assert cropper.crop_face(image)==dict(face_detected=False,crop_rgb=None,bbox=None,confidence=0.0)
        assert faces.crop_face(image,cropper) is None


def test_automatic_fallback_and_haar_confidence(monkeypatch,image):
    def unavailable(*args): raise ImportError('synthetic missing MediaPipe')
    monkeypatch.setattr(faces,'_create_mediapipe',unavailable)
    class Haar:
        def detectMultiScale(self,*args,**kwargs): return [(20,20,100,100)]
    monkeypatch.setattr(faces,'_create_haar',lambda:Haar())
    with faces.FaceCropper() as cropper:
        assert cropper.backend=='haar' and cropper.fallback_reason=='ImportError'
        assert cropper.crop_face(image)['confidence'] is None
    assert cropper._engine is None
    with pytest.raises(RuntimeError,match='MediaPipe'): faces.FaceCropper(backend='mediapipe')


def test_failed_backends_raise_not_no_face(monkeypatch):
    def unavailable(*args): raise RuntimeError('synthetic initialization failure')
    monkeypatch.setattr(faces,'_create_mediapipe',unavailable)
    monkeypatch.setattr(faces,'_create_haar',unavailable)
    with pytest.raises(RuntimeError,match='No face detector'): faces.FaceCropper()


def test_real_bundled_haar_loads():
    with faces.FaceCropper(backend='haar') as cropper:
        assert cropper.backend=='haar' and not cropper._engine.empty()


@pytest.mark.parametrize("bad", [None, np.zeros((10,10),np.uint8),np.zeros((10,10,4),np.uint8),np.zeros((10,10,3),np.float32),np.zeros((0,10,3),np.uint8)])
def test_invalid_crop_input(monkeypatch,bad):
    monkeypatch.setattr(faces,'_create_mediapipe',lambda *args:FakeDetector())
    with faces.FaceCropper() as cropper:
        with pytest.raises((TypeError,ValueError)):cropper.crop_face(bad)


def test_crop_resize_interpolation(monkeypatch):
    monkeypatch.setattr(faces,'_create_mediapipe',lambda *args:FakeDetector([detection(0.1,0.1,0.5,0.5)]))
    original=cv2.resize; modes=[]
    def resize(*args,**kwargs):
        modes.append(kwargs['interpolation']);return original(*args,**kwargs)
    monkeypatch.setattr(cv2,'resize',resize)
    with faces.FaceCropper() as cropper:
        cropper.crop_face(np.zeros((500,500,3),np.uint8))
        cropper.crop_face(np.zeros((50,50,3),np.uint8))
        with pytest.raises(ValueError):cropper.crop_face(np.zeros((50,50,3),np.uint8),out_size=0)
    assert modes==[cv2.INTER_AREA,cv2.INTER_CUBIC]


@pytest.fixture
def video(tmp_path):
    path=tmp_path/'synthetic.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,64))
    assert writer.isOpened(), 'Required synthetic MP4 writer is unavailable'
    try:
        for i in range(10):
            frame=np.zeros((64,64,3),np.uint8);frame[:]=(10+i,20+i,210+i)
            writer.write(frame)
    finally:writer.release()
    return path


def test_uniform_video_sampling_and_rgb(video):
    result=sample_video_frames(video)
    indices=[item['frame_index'] for item in result]
    assert indices==np.linspace(0,9,8,dtype=int).tolist()
    assert len(set(indices))==8 and indices==sorted(indices)
    assert indices[0]==0 and indices[-1]==9
    for item in result:
        assert item['timestamp_sec']==pytest.approx(item['frame_index']/10)
        rgb=item['frame_rgb']
        assert rgb.flags.c_contiguous and rgb.dtype==np.uint8 and rgb.shape==(64,64,3)
        assert rgb[:,:,0].mean()>200 and rgb[:,:,2].mean()<30
    assert len(sample_video_frames(str(video),20))==10
    assert [x['frame_index'] for x in sample_video_frames(video,1)]==[0]


@pytest.mark.parametrize("bad", [0,-1,True,1.5])
def test_invalid_video_sample_count(video,bad):
    with pytest.raises(ValueError):sample_video_frames(video,bad)


def test_missing_invalid_and_corrupt_video(tmp_path):
    with pytest.raises(FileNotFoundError):sample_video_frames(tmp_path/'missing.mp4')
    with pytest.raises(TypeError):sample_video_frames(12)
    with pytest.raises(ValueError,match="Remote UNC"):
        sample_video_frames(r"\\unavailable-server\share\clip.mp4")
    path=tmp_path/'bad.mp4';path.write_bytes(b'broken')
    with pytest.raises(ValueError):sample_video_frames(path)
    wrong=tmp_path/'unsupported.avi';wrong.write_bytes(b'broken')
    with pytest.raises(ValueError):sample_video_frames(wrong)


@pytest.mark.parametrize("count,fps,failed", [(3,0,False),(3,None,False),(3,float('nan'),False),(0,10,False),(3,10,True)])
def test_video_edge_cases_release(tmp_path,monkeypatch,count,fps,failed):
    path=tmp_path/'fixture.mp4';path.touch()
    class Capture:
        released=False
        def isOpened(self):return True
        def get(self,key):return count if key==cv2.CAP_PROP_FRAME_COUNT else fps
        def set(self,*args):return True
        def read(self):return (False,None) if failed else (True,np.zeros((8,8,3),np.uint8))
        def release(self):self.released=True
    cap=Capture();monkeypatch.setattr(cv2,'VideoCapture',lambda *args:cap)
    if not count or failed:
        with pytest.raises(ValueError):sample_video_frames(path)
    else:
        result=sample_video_frames(path)
        assert len(result)==3 and all(item['timestamp_sec'] is None for item in result)
    assert cap.released


@pytest.mark.parametrize("pixel", [0,128,255])
def test_onnx_numerical_contract(pixel):
    image=np.full((224,224,3),pixel,np.uint8)
    tensor=preprocess_for_onnx(image)
    assert tensor.shape==(1,3,224,224) and tensor.dtype==np.float32
    assert tensor.flags.c_contiguous and tensor.strides[-1]>0
    np.testing.assert_allclose(tensor,pixel/255,rtol=0,atol=1e-7)
    assert 0<=tensor.min()<=tensor.max()<=1


def test_flip_and_tta_exact_parity(image):
    original=image.copy()
    normal=preprocess_for_onnx(image);flipped=preprocess_for_onnx(image,True)
    batch=preprocess_tta_pair_for_onnx(image)
    assert batch.shape==(2,3,224,224) and batch.dtype==np.float32 and batch.flags.c_contiguous
    np.testing.assert_array_equal(batch[:1],normal)
    np.testing.assert_array_equal(batch[1:],flipped)
    np.testing.assert_array_equal(flipped,normal[:,:,:,::-1])
    np.testing.assert_array_equal(image,original)


@pytest.mark.parametrize("bad", [np.zeros((225,224,3),np.uint8),np.zeros((224,224),np.uint8),np.zeros((224,224,3),np.float32),None])
def test_invalid_onnx_input(bad):
    with pytest.raises((ValueError,TypeError)):preprocess_for_onnx(bad)


def test_training_validation_shapes_parity(training,image):
    torch,A,_=training
    train=A.get_train_transforms();val=A.get_val_transforms()
    for transform in (train,val):
        t=transform(image=image)['image']
        assert t.shape==(3,224,224) and t.dtype==torch.float32 and 0<=t.min()<=t.max()<=1
    np.testing.assert_array_equal(val(image=image)['image'],val(image=image)['image'])
    np.testing.assert_allclose(val(image=image)['image'].numpy(),preprocess_for_onnx(image)[0],rtol=0,atol=1e-7)
    assert not any(type(t).__name__=='Normalize' for t in train.transforms+val.transforms)


def test_reproducible_advancing_augmentation_sequences(training,image):
    torch,A,_=training
    left=A.get_train_transforms(seed=42);right=A.get_train_transforms(seed=42)
    a=[left(image=image)['image'] for _ in range(5)]
    b=[right(image=image)['image'] for _ in range(5)]
    assert all(torch.equal(x,y) for x,y in zip(a,b))
    assert any(not torch.equal(a[0],x) for x in a[1:])


@pytest.mark.parametrize("quality", [100,80,60,40])
def test_fixed_jpeg_stress(training,image,quality):
    torch,A,_=training
    transform=A.get_jpeg_stress_transform(quality)
    jpeg=transform.transforms[1]
    assert jpeg.quality_range==(quality,quality) and jpeg.p==1
    a=transform(image=image)['image'];b=transform(image=image)['image']
    assert a.shape==(3,224,224) and a.dtype==torch.float32
    assert torch.equal(a,b) and 0<=a.min()<=a.max()<=1
    assert not torch.equal(a,A.get_val_transforms()(image=image)['image'])


@pytest.mark.parametrize("quality", [0,-1,101,True,1.5])
def test_invalid_jpeg_quality(training,quality):
    _,A,_=training
    with pytest.raises(ValueError):A.get_jpeg_stress_transform(quality)


def test_paired_views_shared_orientation_and_pickling(training,image):
    torch,A,_=training
    pair=A.training_views(seed=7)
    clean,compressed=pair(image)
    assert clean.shape==compressed.shape==(3,224,224) and clean.dtype==compressed.dtype==torch.float32
    assert 0<=clean.min()<=clean.max()<=1 and 0<=compressed.min()<=compressed.max()<=1
    # Identical real partners must remain identical under shared random operations.
    shared1,shared2=A.training_views(seed=9)(image,compressed_image=image.copy())
    assert torch.equal(shared1,shared2)
    assert pair.jpeg.transforms[0].p==1 and pair.jpeg.transforms[0].quality_range==(40,95)
    restored=pickle.loads(pickle.dumps(A.training_views(seed=9)))
    c1,c2=restored(image,compressed_image=image.copy());assert torch.equal(c1,c2)
    with pytest.raises(ValueError):pair(image,compressed_image=image[:100])


def test_video_split_determinism_and_small_sets():
    from src.data.datasets import create_video_level_splits
    ids=[str(i) for i in range(30)]+['0','1'];before=ids.copy()
    result=create_video_level_splits(ids)
    assert ids==before and result==create_video_level_splits(list(reversed(ids)))
    assert set.union(*result.values())==set(ids)
    assert all(result.values())
    assert not result['train']&result['val'] and not result['val']&result['test'] and not result['test']&result['train']
    assert create_video_level_splits(['a'])==dict(train={'a'},val=set(),test=set())
    small=create_video_level_splits(['a','b']);assert small['train'] and small['test'] and not small['val']
    with pytest.raises(ValueError):create_video_level_splits([])


@pytest.mark.parametrize("train,val", [(0,.15),(.7,-1),(.8,.2),(.9,.2),(float('nan'),.1),(True,.1)])
def test_invalid_split_ratios(train,val):
    from src.data.datasets import create_video_level_splits
    with pytest.raises(ValueError):create_video_level_splits(['000','001','002'],train,val)


def test_ffpp_grouping_and_source_leakage():
    from src.data.datasets import group_ffpp_sources,create_ffpp_splits,validate_source_disjoint_splits
    related={'000.mp4','003.mp4','000_003.mp4','003_000.mp4',
             'Deepfakes/c23/videos/000_003.mp4','FaceSwap/c40/000_003/frame0001.png',
             'c23/003/000123.jpg'}
    ids=list(related)+['100.mp4','200.mp4','300.mp4']
    assert related in group_ffpp_sources(ids)
    result=create_ffpp_splits(ids)
    assert set.union(*result.values())==set(ids)
    assert any(related<=split for split in result.values())
    validate_source_disjoint_splits(result)
    assert result==create_ffpp_splits(list(reversed(ids)))
    with pytest.raises(ValueError,match='overlaps'):
        validate_source_disjoint_splits(dict(train=['000_003'],val=['003'],test=[]))


def test_official_ffpp_definitions():
    from src.data.datasets import create_ffpp_splits
    official=dict(train=[['000','003']],val=[['100','101']],test=[['200','201']])
    result=create_ffpp_splits(['c23/000_003.mp4','c40/003_000.mp4','100.mp4','200_201.mp4'],official_splits=official)
    assert result['train']=={'c23/000_003.mp4','c40/003_000.mp4'}
    assert result['val']=={'100.mp4'} and result['test']=={'200_201.mp4'}
    with pytest.raises(ValueError):create_ffpp_splits(['999.mp4'],official_splits=official)
    with pytest.raises(ValueError):create_ffpp_splits(['000_100.mp4'],official_splits=official)


def test_hf_remapping_and_explicit_standardized_path():
    from src.data.datasets import remap_hf_deepfake_label,standardize_training_labels
    from src.data.labels import HF_STARTER,FFPP
    assert [remap_hf_deepfake_label(x) for x in (0,1)]==[1,0]
    assert standardize_training_labels([0,1],sources=HF_STARTER)==[1,0]
    assert standardize_training_labels([1.,0.],sources=HF_STARTER,labels_are_standardized=True)==[1,0]
    assert standardize_training_labels([0,1],sources=FFPP)==[0,1]
    for bad in (2,-1,True,0.5):
        with pytest.raises(ValueError):remap_hf_deepfake_label(bad)
    with pytest.raises(ValueError):standardize_training_labels([2],sources=HF_STARTER,labels_are_standardized=True)
    notebook=json.loads(Path('notebooks/02_train_compact_mevit.ipynb').read_text())
    code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    node=next(n for n in ast.walk(ast.parse(code)) if isinstance(n,ast.FunctionDef) and n.name=='train_step')
    assert 'labels_are_standardized' in [arg.arg for arg in node.args.kwonlyargs]
    assert 'standardize_training_labels' in ast.unparse(node)


@pytest.mark.parametrize("mode", ['RGB','L','RGBA'])
def test_synthetic_hf_dataset(training,mode):
    torch,_,D=training
    split=[{'image':Image.new(mode,(250,230)), 'label':0}, {'image':np.zeros((224,224,3),np.uint8),'label':1}]
    dataset=D.HFDeepfakeDataset(split)
    x,y,domain=dataset[0]
    assert x.shape==(3,224,224) and x.dtype==torch.float32 and y==1.0 and domain==0
    assert dataset[1][1]==0.0 and dataset.labels_are_standardized
    with pytest.raises(ValueError):D.HFDeepfakeDataset([])
    renamed=D.HFDeepfakeDataset([{'pixels':split[0]['image'],'target':0}],image_column='pixels',label_column='target')
    assert renamed[0][1]==1.0


def test_ffpp_frames_labels_domains_and_missing_files(training,tmp_path):
    torch,_,D=training
    path=tmp_path/'face.png';Image.new('RGB',(224,224),(10,20,30)).save(path)
    dataset=D.FFPPFrameDataset([(path,0,0),(str(path),1,1)])
    assert [dataset[i][1:] for i in (0,1)]==[(0.0,0),(1.0,1)]
    x=dataset[0][0];assert x.dtype==torch.float32 and x.shape==(3,224,224)
    assert x[0].mean().item()==pytest.approx(10/255,abs=1e-6)
    for record in [(path,2,0),(path,1,2),(path,True,0)]:
        with pytest.raises(ValueError):D.FFPPFrameDataset([record])
    with pytest.raises(FileNotFoundError):D.FFPPFrameDataset([(tmp_path/'missing.png',1,0)])[0]
    broken=tmp_path/'broken.png';broken.write_bytes(b'bad')
    with pytest.raises(OSError):D.FFPPFrameDataset([(broken,1,0)])[0]
    ai=D.FFPPFrameDataset([(path,1,0),(path,1,1)],source='ai_generated')
    assert ai.source=='ai_generated' and [ai[i][1:] for i in (0,1)]==[(1.0,0),(1.0,1)]
    with pytest.raises(ValueError):D.FFPPFrameDataset([(path,0,0)],source='ai_generated')


def test_dataset_pairing_correspondence(training,tmp_path):
    torch,A,D=training
    path=tmp_path/'face.png';Image.new('RGB',(224,224),(60,80,90)).save(path)
    clean=D.FFPPFrameDataset([(path,1,0)])
    compressed=D.FFPPFrameDataset([(path,1,1)])
    paired=D.PairedFaceDataset(clean,compressed,pair_ids=[('000_003',5)],compressed_pair_ids=[('000_003',5)])
    first,second,label=paired[0];assert torch.equal(first,second) and label==1.0
    synthetic=D.PairedFaceDataset(clean);assert synthetic[0][2]==1.0
    with pytest.raises(ValueError):D.PairedFaceDataset(clean,compressed)
    with pytest.raises(ValueError):D.PairedFaceDataset(clean,compressed,pair_ids=[('000_003',5)],compressed_pair_ids=[('000_003',6)])
    wrong=D.FFPPFrameDataset([(path,0,1)])
    bad=D.PairedFaceDataset(clean,wrong,pair_ids=[('000_003',5)],compressed_pair_ids=[('000_003',5)])
    with pytest.raises(ValueError):bad[0]
    restored=pickle.loads(pickle.dumps(paired));assert restored[0][2]==1.0


def test_seed_and_windows_spawn_workers(training):
    torch,A,D=training
    dataset=D.HFDeepfakeDataset([{'image':Image.new('RGB',(224,224)), 'label':i%2} for i in range(4)],transform=A.get_train_transforms())
    outputs=[]
    for _ in range(2):
        loader=torch.utils.data.DataLoader(dataset,batch_size=2,num_workers=1,
            multiprocessing_context='spawn',worker_init_fn=D.seed_worker,generator=D.seed_everything(42))
        outputs.append([(x.clone(),y.clone()) for x,y,domain in loader])
    assert all(torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]) for a,b in zip(*outputs))


def test_training_imports_are_lazy():
    code=r'''
import builtins, random, numpy as np
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name.split('.')[0] in {'torch','albumentations','timm','torchvision'}:
        raise AssertionError('training import: '+name)
    return original(name,*args,**kwargs)
builtins.__import__=blocked
random.seed(125);np.random.seed(125)
py_state=random.getstate();np_state=np.random.get_state()
from src.data.face_crop import FaceCropper,expand_and_clamp_bbox
from src.data.media import sample_video_frames
from src.data.augmentations import preprocess_for_onnx,preprocess_tta_pair_for_onnx
assert random.getstate()==py_state
assert np.array_equal(np.random.get_state()[1],np_state[1])
a=preprocess_for_onnx(np.zeros((224,224,3),np.uint8))
assert a.shape==(1,3,224,224)
assert preprocess_tta_pair_for_onnx(np.zeros((224,224,3),np.uint8)).shape==(2,3,224,224)
'''
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
