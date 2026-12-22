#!/usr/bin/env python3
"""A6000: corrected DroneVehicle HBB protocol. No experiment starts without an action."""
import argparse, collections, csv, fcntl, hashlib, json, os, shutil, statistics, subprocess, sys
import xml.etree.ElementTree as ET
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import yaml
REPRO=Path(__file__).resolve().parents[1]
D=Path(__file__).resolve().parent
A=Path(os.environ.get('LCPA_DV_OUT', str(D/'work'/'corrected')))
B=Path(os.environ.get('LCPA_DV_TMP', '/tmp/lcpa_dv_test'))
W=B/'corrected'
DV=Path(os.environ.get('DRONEVEHICLE_ROOT', ''))
Y=Path(os.environ.get('YOLOV5_WEIGHTS', 'yolov5su.pt'))
ROOT=Path(os.environ.get('LCPA_PROJECT_ROOT', str(REPRO)))
R=REPRO
S=R/'scripts'
AD=R/'scripts'/'adapters'
M=('LCPA','LF','UL','UF','SUM','PIAFusion','FreeFusion','IR','RGB')
SEEDS=(0,1,2)
CK={'LCPA':'lcpa_clean','LF':'abl_2x2_LF','UL':'abl_2x2_UL','UF':'lcpa_clean'}
NAMES=['car','truck','bus','van','freight car']
NUM={'train':4000,'val':1469,'test':8980}
EXPECTED={'train':73066,'val':24490,'test':159612}
def require(ok,info):
    if not ok: raise RuntimeError(str(info))
def sha(x):
    return hashlib.sha256(x.read_bytes()).hexdigest()
def save(f,v):
    f.parent.mkdir(parents=True,exist_ok=True)
    t=f.with_name(f.name+'.part')
    t.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
    t.replace(f)
def lock(f,v):
    if f.exists():require(json.loads(f.read_text())==v,('frozen manifest changed',f))
    else:save(f,v)
def link(src,dst):
    if dst.is_symlink():require(dst.resolve()==src.resolve(),dst)
    else:dst.symlink_to(src)
def stems(phase):
    if phase=='test':
        ids=sorted(q.stem for q in (B/'test/xml').glob('*.xml'))
    else:ids=sorted((R/f'splits/dv_{phase}_reference_only.txt').read_text().splitlines())
    require(len(ids)==len(set(ids))==NUM[phase],(phase,len(ids)))
    return ids
def convert(f,counts):
    result=[]
    for obj in ET.parse(f).findall('object'):
        c=' '.join(obj.findtext('name','').strip().lower().replace('_',' ').split())
        if c=='feright car':c='freight car'
        require(c in NAMES,(f,c))
        poly=obj.find('polygon');bb=obj.find('bndbox')
        if poly is not None:
            xs=[float(poly.findtext(f'x{i}')) for i in range(1,5)]
            ys=[float(poly.findtext(f'y{i}')) for i in range(1,5)]
        elif bb is not None:
            xs=[float(bb.findtext(k)) for k in ['xmin','xmax']]
            ys=[float(bb.findtext(k)) for k in ['ymin','ymax']]
        elif obj.find('point') is not None:
            counts['point']+=1;continue
        else:raise ValueError(f)
        x1,x2=max(0,min(xs)-100),min(640,max(xs)-100)
        y1,y2=max(0,min(ys)-100),min(512,max(ys)-100)
        if x2-x1<3 or y2-y1<3:counts['too_small']+=1;continue
        counts['before_dedup']+=1
        line=f'{NAMES.index(c)} {(x1+x2)/1280:.6f} {(y1+y2)/1024:.6f} {(x2-x1)/640:.6f} {(y2-y1)/512:.6f}'
        if line in result:counts['duplicate']+=1;continue
        result.append(line);counts[c]+=1;counts['written']+=1
    return ''.join(x+'\n' for x in result)
def call(cmd,log):
    print('START',log,flush=True)
    with log.open('a') as stream:
        subprocess.run([str(i) for i in cmd],cwd=ROOT,check=True,stdout=stream,stderr=subprocess.STDOUT)
def prepare():
    require(str(DV) not in ('', '.'), 'Set DRONEVEHICLE_ROOT to the DroneVehicle data directory')
    B.mkdir(exist_ok=True)
    require(shutil.disk_usage(B).free>4*1024**3,'Low temporary disk space; check df -h /tmp')
    if not (B/'test/xml').is_dir() or any(len(list((B/'test'/q).glob('*.jpg')))!=8980 for q in ('rgb','ir')) or len(list((B/'test/xml').glob('*.xml')))!=8980:
        os.environ.update(D=str(D),B=str(B),DV=str(DV))
        call([sys.executable,'-u',D/'prepare.py'],A/'restore.log')
    meta={};previous=set()
    import ultralytics
    require(ultralytics.__version__=='8.4.60',ultralytics.__version__)
    pia_dir=Path(os.environ.get('PIAFUSION_DIR',''))
    ff_dir=Path(os.environ.get('FREEFUSION_DIR',''))
    deps={'yolov5_weights':Y,'run_dv':Path(__file__),'rgcpf':S/'rgcpf.py','cph':S/'cph.py',
          'fuse_convex_sum':S/'fuse_convex_sum.py','adapter_pia':AD/'fuse_piafusion.py',
          'adapter_ff':AD/'fuse_freefusion.py',
          'pia_weights':pia_dir/'pretrained'/'fusion_model_epoch_29.pth',
          'freefusion_weights':Path(os.environ.get('FREEFUSION_WEIGHTS',str(ff_dir/'checkpoints'/'whu'/'model_whu.pth')))}
    deps.update((c,R/f'ckpts/{c}.pth') for c in sorted(set(CK.values())))
    missing=[str(v) for v in deps.values() if not Path(v).is_file()]
    require(not missing,('Set PIAFUSION_DIR, FREEFUSION_DIR, YOLOV5_WEIGHTS or provide files',missing))
    lock(A/'inputs.json',{k:sha(Path(v)) for k,v in deps.items()})
    for phase in NUM:
        ids=stems(phase)
        base=B/'test' if phase=='test' else DV/'dv'/phase
        xml=base/'xml' if phase=='test' else DV/'extracted'/phase/(phase+'labelr')
        dest=W/'input'/phase
        for q in ['ir','rgb','labels']:(dest/q).mkdir(parents=True,exist_ok=True)
        h=hashlib.sha256();counts=collections.Counter();pairs=set()
        for stem in ids:
            pair=[]
            for q in ['ir','rgb']:
                src=base/q/(stem+'.jpg')
                require(src.is_file(),src)
                link(src,dest/q/src.name)
                pair.append(sha(src))
            pairs.add(tuple(pair))
            lines=convert(xml/(stem+'.xml'),counts)
            target=dest/'labels'/(stem+'.txt')
            if target.exists():require(target.read_text()==lines,target)
            else:target.write_text(lines)
            h.update((stem+'|'+'|'.join(pair)+'|'+lines).encode())
        require(counts['before_dedup']==EXPECTED[phase],(phase,counts))
        require(not previous.intersection(pairs),('identical RGB+IR pair across splits; review before continuing',phase))
        previous.update(pairs)
        meta[phase]=dict(counts,images=len(ids),digest=h.hexdigest())
        print(phase,meta[phase],flush=True)
    lock(A/'splits.json',meta)
def images(m,phase):
    base=W/'input'/phase
    ds=W/'ds'/m
    dest=ds/'images'/phase
    dest.mkdir(parents=True,exist_ok=True)
    (ds/'labels').mkdir(exist_ok=True)
    link(base/'labels',ds/'labels'/phase)
    ids=stems(phase)
    suffix='.jpg' if m in ('IR','RGB') else '.png'
    marker=ds/(phase+'.complete')
    def valid():
        return {x.stem for x in dest.glob('*'+suffix) if x.is_file() and x.stat().st_size>0}==set(ids)
    if marker.exists() and valid():return
    require(shutil.disk_usage(B).free>10*1024**3,'Low disk space, inspect /tmp before retry')
    if m in ('IR','RGB'):
        for k in ids:link(base/m.lower()/(k+suffix),dest/(k+suffix))
    else:
        cmd=[sys.executable,'-u']
        if m in CK:
            cmd += [S/'rgcpf.py','--mode','fuse','--ckpt',R/f'ckpts/{CK[m]}.pth']
            if m=='UF':cmd+=['--ablate_gains','--fix_lo','0.35','--fix_hi','1.40']
            if m=='UL':cmd+=['--ablate_gains']
            if m=='LF':cmd+=['--fix_lo','0.35','--fix_hi','1.40']
        if m=='SUM':cmd += [S/'fuse_convex_sum.py']
        if m in ('PIAFusion','FreeFusion'):
            cmd += [AD/('fuse_'+m.lower()+'.py'),'--ir',base/'ir','--rgb',base/'rgb']
        else:cmd += ['--ir_dir',base/'ir','--vis_dir',base/'rgb']
        call(cmd+['--out',dest],A/f'fuse_{m}_{phase}.log')
    require(valid(),(phase,m,'missing/empty outputs'))
    marker.touch()
def config(m,test=False):
    ds=W/'ds'/m
    cfg=dict(path=str(ds),train='images/train',val='images/val',names=NAMES)
    if test:cfg['test']='images/test'
    p=ds/('eval.yaml' if test else 'train.yaml')
    p.write_text(yaml.safe_dump(cfg,sort_keys=False))
    return str(p)
def runpath(m,i):return A/'runs'/f'{m}_s{i}'
def weights(m,i):return runpath(m,i)/'weights/best.pt'
def train_one(m,i):
    from ultralytics import YOLO
    p=runpath(m,i)
    # Preserve incomplete attempts. Each retry starts from identical initialization.
    if p.exists():
        import time
        p.rename(p.with_name(p.name+'.incomplete.'+str(time.time_ns())))
    YOLO(str(Y)).train(data=config(m),epochs=50,imgsz=640,batch=16,device='0',
        optimizer='SGD',lr0=.01,lrf=.01,warmup_epochs=3.,seed=i,deterministic=True,
        workers=8,project=str(p.parent),name=p.name,exist_ok=True,plots=False)
    require(sum(1 for row in csv.DictReader((p/'results.csv').read_text().splitlines()))==50,p)
    save(p/'completed.json',{'best':sha(weights(m,i))})
def trained(m,i):
    f=runpath(m,i)/'completed.json'
    if not f.exists():return False
    require(json.loads(f.read_text())['best']==sha(weights(m,i)),f)
    return True
def freeze():
    state={}
    for m in M:
        for i in SEEDS:
            require(trained(m,i),('train first',m,i))
            state[f'{m}_s{i}']=sha(weights(m,i))
    lock(A/'frozen.json',state)
def train(pilot=False):
    for i in SEEDS:
        for m in M:
            if pilot and (m!='LCPA' or i!=0):return
            if trained(m,i):continue
            for phase in ('train','val'):images(m,phase)
            call([sys.executable,'-u',__file__,'_train',m,str(i)],A/f'train_{m}_s{i}.log')
            require(trained(m,i),(m,i))
    freeze()
def test():
    freeze()
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    import logging
    class Guard(logging.Handler):
        def emit(self,record):
            if 'NMS time limit' in record.getMessage():raise RuntimeError('NMS timeout; retry test on idle GPU')
    LOGGER.addHandler(Guard())
    for m in M:
        images(m,'test')
        for i in SEEDS:
            name=f'{m}_s{i}'; f=A/'test'/f'{name}.json'
            if f.exists():
                require(json.loads(f.read_text())['sha256']==sha(weights(m,i)),f)
                continue
            model=YOLO(str(weights(m,i)))
            observed=[]
            model.add_callback('on_val_end',lambda val: observed.append(int(val.seen)))
            metrics=model.val(data=config(m,True),split='test',imgsz=640,batch=16,
                    workers=4,device='0',half=False,augment=False,plots=False,verbose=False,
                    project=str(A/'eval'),name=name,exist_ok=True)
            require(observed==[8980],('test size',observed))
            require(int(metrics.box.nc)==5 and len(metrics.box.ap_class_index)==5,m)
            save(f,dict(method=m,seed=i,sha256=sha(weights(m,i)),map50=100*float(metrics.box.map50),
                map5095=100*float(metrics.box.map),classes={NAMES[int(c)]:[100*float(metrics.box.ap50[j]),100*float(metrics.box.ap[j])] for j,c in enumerate(metrics.box.ap_class_index)}))
            print('SAVED',name,flush=True)
    summary()
def summary():
    rows=[];scores={}
    for m in M:
        v=[json.loads((A/'test'/f'{m}_s{i}.json').read_text()) for i in SEEDS]
        scores[m]=v
        row=[m]
        for k in ['map50','map5095']:
            a=[q[k] for q in v]
            row.extend(a+[statistics.mean(a),statistics.stdev(a)])
        rows.append(row)
    rows.sort(key=lambda r:r[9], reverse=True)
    with (A/'summary.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['method']+[k+'_'+z for k in ['mAP50','mAP50-95'] for z in ['s0','s1','s2','mean','sample_sd']])
        wr.writerows(rows)
    with (A/'contrasts.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['LCPA_minus','metric','s0','s1','s2','mean_pp','positive_seeds'])
        for m in M[1:]:
            for k in ['map50','map5095']:
                a=[u[k]-v[k] for u,v in zip(scores['LCPA'],scores[m])]
                wr.writerow([m,k,*a,statistics.mean(a),sum(x>0 for x in a)])
    print('method      mAP50      mAP50-95')
    for v in rows:print(f'{v[0]:12} {v[4]:.3f}      {v[9]:.3f}')
if __name__=='__main__':
    os.chdir(ROOT)
    if sys.argv[1:2]==['_train']:
        train_one(sys.argv[2],int(sys.argv[3]));sys.exit(0)
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','pilot','train','test','all','summary'])
    mode=p.parse_args().mode
    A.mkdir(parents=True,exist_ok=True)
    guard=(A/'run.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if mode=='summary':summary()
    else:
        prepare()
        if mode in ('pilot','train','all'):train(mode=='pilot')
        if mode in ('test','all'):test()
