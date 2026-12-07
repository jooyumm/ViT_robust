"""00 공통 실행 엔진(지표 계산·결과 JSON 저장 포함)과 00_ca 그림: 고정 프로토콜을 test 2000장·3seed로 shard 실행하고 결과·그림 00~04를 게시한다.

실험별 조건과 그림은 같은 폴더의 01_baseline.py ~ 04_patchfool_randsel.py에 있다. 00_ca는 모든 실행이 공유하는 Clean Accuracy라 여기서 그린다.

사용: python 00_patch_size_tradeoff/experiments/main.py --stage freeze|validate|test|publish --run-root <run> [--task i]
      python 00_patch_size_tradeoff/experiments/main.py --stage plot          # 00_ca만 다시 그림
"""
import argparse,json,re,sys,shutil,subprocess,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent
sys.path[:0]=[str(PROJECT),str(Path(__file__).parent)]
import numpy as np
import torch
import torch.nn.functional as F
from src.provenance import atomic_json,sha256,model_hash
from src.prepare_data.load_dataset import ManifestDataset
from src.load_models import load_vit_model
from src.run_attacks import patch_fool_attack,lavan_attack
from src.evaluation import classification_metrics,classification_from_counts
from fig_common import collect_results,plot_ca

HERE=Path(__file__).resolve().parent
EXPERIMENTS=['01_baseline','02_lavan_fixedloc','03_patchfool_areamatch','04_patchfool_randsel']
CAPTION=' (fixed test n=2000; 3 seeds; best candidates within frozen budgets)'
RESULT_DIR=ROOT/'result/metrics'
FIG_DIR=ROOT/'result/figs'


def compute_confusion_counts(preds_clean,preds_adv,labels):
    """clean·공격 예측과 정답으로 A/B/C/D 개수를 센다."""
    counts=classification_metrics(labels,preds_clean,preds_adv)['counts']
    return dict(zip(('A','B','C','D'),counts.values()))


def compute_metrics_from_counts(A,B,C,D):
    """A/B/C/D 개수에서 퍼센트 지표를 계산한다."""
    m=classification_from_counts(A,B,C,D)
    result={key:(100*m[name] if m[name] is not None else None) for key,name in
            [('CA','clean_accuracy'),('ERA','empirical_robust_accuracy'),
             ('ASR','attack_success_rate'),('AUA','accuracy_under_attack')]}
    result.update(A=A,B=B,C=C,D=D,valid=m['n'],metric_version=2,
                  classification=m,acc_drop=result['CA']-result['AUA'] if m['n'] else None)
    return result


def save_result(folder, record):
    """조건·모델·seed별 JSON 하나를 성공한 실행의 최종 수치로 교체한다."""
    if not re.fullmatch(r'[A-Za-z0-9_-]*',record['tag']):
        raise ValueError('tag에는 영문·숫자·밑줄·하이픈을 사용하세요.')
    content=json.dumps(record,indent=2,allow_nan=False)+'\n'
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{record['attack']}_P{record['patch_size']}_tag-{record['tag'] or 'baseline'}_seed{record['seed']}.json"
    pending=path.with_suffix('.pending')
    try:
        pending.write_text(content)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


class SuccessFound(Exception):pass


class CandidateSearch:
    """clean 입력을 포함한 후보 중 실제 오분류를 우선, 없으면 CE 최대 후보를 남긴다."""
    def __init__(self,image,label,logits):
        """clean 입력을 첫 후보로 둔다."""
        self.image=image.detach().clone();self.label=label
        self.pred=int(logits.argmax(-1));self.loss=float(F.cross_entropy(logits,label));self.failed=self.pred!=int(label)
        self.observed=0
    def __call__(self,image,logits):
        """공격 중 후보 하나를 평가하고, 오분류면 탐색을 멈춘다."""
        self.observed+=1
        if not bool(torch.isfinite(logits).all()):raise ValueError('Non-finite logits')
        pred=int(logits.argmax(-1));loss=float(F.cross_entropy(logits,self.label));failed=pred!=int(self.label)
        if (failed and not self.failed) or (failed==self.failed and loss>self.loss):
            self.image=image.detach().clone();self.pred=pred;self.loss=loss;self.failed=failed
        if self.failed:raise SuccessFound()


def search_one(model,image,label,condition,seed,index):
    """이미지 한 장에 restart 예산 내에서 공격하고 최종 후보를 검증해 반환한다."""
    with torch.no_grad():clean_logits=model(image)
    search=CandidateSearch(image,label,clean_logits);used=0
    if not search.failed:
        for restart in range(condition['restarts']):
            used+=1;value=seed+1009*index+104729*restart;torch.manual_seed(value);np.random.seed(value)
            try:
                if condition['attack']=='patch_fool':
                    _,weights=patch_fool_attack(model,image,label,image.device,**condition['config'],candidate_callback=search);del weights
                else:lavan_attack(model,image,label,image.device,**condition['config'],candidate_callback=search)
            except SuccessFound:break
    with torch.no_grad():actual=int(model(search.image).argmax(-1))
    if actual!=search.pred:raise ValueError('Saved candidate prediction mismatch')
    validate_candidate(image,search.image,condition)
    return search.image,int(clean_logits.argmax(-1)),actual,used,search.observed


def validate_candidate(clean,adv,c):
    """후보가 픽셀 범위와 공격별 면적·위치 예산을 지키는지 확인한다."""
    if not bool(torch.isfinite(adv).all() and (adv>=-1).all() and (adv<=1).all()):raise ValueError('Invalid pixels')
    changed=(adv!=clean).any(1)[0];coords=changed.nonzero()
    if c['attack']=='lavan':
        side=max(1,int((224*224*c['config']['patch_ratio'])**.5))
        if int(changed.sum())>side*side:raise ValueError('LaVAN area exceeded')
        if len(coords) and not bool((coords.max(0).values-coords.min(0).values<side).all()):raise ValueError('LaVAN support')
    else:
        p=c['patch'];count=c['config']['num_patch']
        cells=changed.reshape(224//p,p,224//p,p).any((1,3))
        if int(changed.sum())>count*p*p or int(cells.sum())>count:raise ValueError('PatchFool area exceeded')
        if c['config']['patch_select']=='Contiguous' and len(coords):
            lo=coords.min(0).values;hi=coords.max(0).values
            if not bool((hi-lo<16).all() and (lo%16==0).all()):raise ValueError('Contiguous alignment')


def load_plan(run):
    """실행 폴더의 plan.json을 읽는다."""
    return json.loads((run/'plan.json').read_text())


def freeze(run):
    """train 점검 결과로 조건·예산을 고정한다."""
    plan=load_plan(run);checks=Path(plan['train_checks'])
    pipeline=json.loads((checks/'pipeline/report.json').read_text())
    if pipeline['state']!='COMPLETED' or pipeline['condition_count']!=10:raise ValueError('Pipeline check incomplete')
    reports=[json.loads((checks/f'strength/case_{i}/report.json').read_text()) for i in range(10)]
    paths=reports[0]['sample_paths'];sources=reports[0]['source_sha256'];conditions=[]
    with zipfile.ZipFile(run/'source_snapshot.zip') as bundle:
        import hashlib
        for name,digest in sources.items():
            if name.endswith('check_before_rerun.py'):continue
            if hashlib.sha256(bundle.read(name)).hexdigest()!=digest:raise ValueError('Train and frozen source mismatch: '+name)
    for i,r in enumerate(reports):
        if r['state']!='COMPLETED' or not r['budget_checks'] or not r['paired_metric_checks'] or r['sample_paths']!=paths or r['source_sha256']!=sources:raise ValueError('Train validation mismatch')
        high=r['rows'][-1]['metrics'];mid=r['rows'][-2]['metrics']
        conditions.append(dict(index=i,attack=r['attack'],patch=r['patch'],tag=r['tag'],config=r['config'],restarts=r['restarts'],
            model_sha256=r['model_sha256'],train_diagnostic=dict(n=r['n'],iteration_gain=mid['best_single']['empirical_robust_accuracy']-high['best_single']['empirical_robust_accuracy'],
            restart_gain=high['best_single']['empirical_robust_accuracy']-high['best_restarts']['empirical_robust_accuracy'],
            final_iterate_gap=high['final']['empirical_robust_accuracy']-high['best_single']['empirical_robust_accuracy'])))
    if sha256(plan['split_manifest'])!=plan['split_manifest_sha256']:raise ValueError('Split changed')
    plan.update(state='FROZEN',conditions=conditions,selection_rule='Use highest train-probed iterations and all probed restarts; candidate-set failure preservation; no saturation guarantee from n=16',
                candidate_rule='Include clean input. Stop on first verified failure (same target ERA/ASR outcome as continued search); otherwise keep max CE. Restarts stop on success. Clean-wrong samples need no attack.',
                transfer_scope='Early stopping evaluates target robustness; generated candidates are not claimed maximally transferable')
    atomic_json(run/'plan.json',plan)
    atomic_json(run/'frozen_protocol.json',{k:plan[k] for k in ('conditions','selection_rule','candidate_rule','transfer_scope','split_manifest_sha256')})


def configure():
    """스레드 수와 TF32 비활성화를 고정한다."""
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def validate(run):
    """고정한 조건을 train 1장으로 한 번씩 돌려 실행 경로를 확인한다."""
    plan=load_plan(run)
    if plan['state']!='FROZEN':raise ValueError('Protocol not frozen')
    configure();dataset=ManifestDataset(plan['split_manifest'],'train');report=dict(state='RUNNING',split='train',n=1,conditions=[])
    path=run/'validated_protocol.json';atomic_json(path,report)
    try:
        for patch in (8,16):
            model=load_vit_model(patch,'cuda',strict=True).requires_grad_(False)
            selected=None
            for i in range(16):
                image,label=dataset[i];image=image[None].cuda()
                with torch.no_grad():correct=int(model(image).argmax(-1))==label
                if correct:selected=(i,image,label);break
            if selected is None:raise ValueError('No clean-correct train probe in first 16 images')
            sample_index,x,label=selected;y=torch.tensor([label],device='cuda')
            for c in plan['conditions']:
                if c['patch']!=patch:continue
                if model_hash(model)!=c['model_sha256']:raise ValueError('Checkpoint mismatch')
                adv,cp,ap,used,observed=search_one(model,x,y,c,42,0)
                report['conditions'].append(dict(index=c['index'],train_index=sample_index,clean_prediction=cp,attack_prediction=ap,restarts_used=used,candidates_observed=observed))
                atomic_json(path,report)
            del model;torch.cuda.empty_cache()
        report['state']='COMPLETED';atomic_json(path,report)
    except BaseException as error:
        report.update(state='FAILED',error=repr(error));atomic_json(path,report);raise


def test_shard(run,index):
    """test shard 하나를 공격해 공격본과 예측을 저장한다."""
    plan=load_plan(run);validation=json.loads((run/'validated_protocol.json').read_text())
    if plan['state']!='FROZEN' or validation['state']!='COMPLETED':raise ValueError('Validation gate not passed')
    if sha256(run/'source_snapshot.zip')!=plan['source_snapshot_sha256'] or sha256(plan['split_manifest'])!=plan['split_manifest_sha256']:raise ValueError('Frozen inputs changed')
    task=plan['tasks'][index];c=plan['conditions'][task['condition']];configure()
    out=run/'shards'/f'{index:03d}.json';out.parent.mkdir(exist_ok=True)
    status=dict(state='RUNNING',task=task,processed=0);atomic_json(out,status)
    archive=Path(plan['attack_archive'])/f"case_{c['index']}_seed_{task['seed']}_{task['start']:04d}.npz"
    archive.parent.mkdir(parents=True,exist_ok=True)
    if archive.exists():raise FileExistsError(archive)
    try:
        data=ManifestDataset(plan['split_manifest'],'test')
        if len(data)!=2000:raise ValueError('Expected full locked test')
        model=load_vit_model(c['patch'],'cuda',strict=True).requires_grad_(False);before=model_hash(model)
        if before!=c['model_sha256']:raise ValueError('Checkpoint mismatch')
        np.testing.assert_allclose(model.pretrained_cfg['mean'],(.5,)*3);np.testing.assert_allclose(model.pretrained_cfg['std'],(.5,)*3)
        clean=[];attack=[];labels=[];images=[];used_restarts=[];observed_counts=[];sample_paths=[]
        for i in range(task['start'],task['stop']):
            x,y=data[i];x=x[None].cuda();y=torch.tensor([y],device='cuda')
            adv,cp,ap,used,observed=search_one(model,x,y,c,task['seed'],i)
            clean.append(cp);attack.append(ap);labels.append(int(y));images.append(adv[0].cpu().numpy());used_restarts.append(used);observed_counts.append(observed);sample_paths.append(data.samples[i]['path'])
            status['processed']=len(labels);atomic_json(out,status)
        if model_hash(model)!=before:raise ValueError('Model changed')
        np.savez_compressed(archive,images=np.stack(images),label=labels,clean_prediction=clean,attack_prediction=attack,
            sample_path=sample_paths,sample_index=np.arange(task['start'],task['stop']),restarts_used=used_restarts,candidates_observed=observed_counts)
        status.update(state='COMPLETED',split='test',n=len(labels),model_sha256=before,archive=str(archive),archive_sha256=sha256(archive),
                      source_snapshot_sha256=plan['source_snapshot_sha256'],split_manifest_sha256=plan['split_manifest_sha256'])
        atomic_json(out,status)
    except BaseException as error:
        status.update(state='FAILED',error=repr(error));atomic_json(out,status);raise


def publish(run):
    """shard를 조건·seed별 최종 JSON으로 모으고 그림 00~04를 만들어 result/에 복사한다."""
    plan=load_plan(run);data=ManifestDataset(plan['split_manifest'],'test');records=[]
    for c in plan['conditions']:
        for seed in plan['seeds']:
            tasks=[t for t in plan['tasks'] if t['condition']==c['index'] and t['seed']==seed]
            labels=[];clean=[];attack=[];paths=[];archives=[]
            for t in tasks:
                r=json.loads((run/'shards'/f"{t['index']:03d}.json").read_text())
                if r['state']!='COMPLETED' or r['task']!=t or r['source_snapshot_sha256']!=plan['source_snapshot_sha256'] or r['split_manifest_sha256']!=plan['split_manifest_sha256']:raise ValueError('Shard mismatch')
                p=Path(r['archive'])
                if sha256(p)!=r['archive_sha256']:raise ValueError('Archive changed')
                with np.load(p) as z:
                    np.testing.assert_array_equal(z['sample_index'],np.arange(t['start'],t['stop']))
                    labels.extend(z['label'].tolist());clean.extend(z['clean_prediction'].tolist());attack.extend(z['attack_prediction'].tolist());paths.extend(z['sample_path'].tolist())
                archives.append(dict(path=str(p),sha256=r['archive_sha256']))
            if len(labels)!=2000 or paths!=[row['path'] for row in data.samples] or labels!=[row['label'] for row in data.samples]:raise ValueError('Wrong test population')
            counts=compute_confusion_counts(np.array(clean),np.array(attack),np.array(labels));m=compute_metrics_from_counts(**counts)
            record=dict(metric_version=2,attack=c['attack'],patch_size=c['patch'],tag=c['tag'],seed=seed,num_samples=2000,batch_size=1,
                split='test',sample_paths=paths,split_manifest=plan['split_manifest'],split_manifest_sha256=plan['split_manifest_sha256'],
                model_sha256=c['model_sha256'],attack_config=c['config'],restarts=c['restarts'],candidate_rule=plan['candidate_rule'],
                predictions=dict(labels=labels,clean=clean,attack=attack),metrics=m,attack_archives=archives,source_snapshot_sha256=plan['source_snapshot_sha256'])
            records.append(save_result(run/'metrics',record))
    stage=run/'figures';stage.mkdir(exist_ok=True)
    draw_all(run/'metrics',stage)
    names=['00_ca.png']+[name+'.png' for name in EXPERIMENTS]
    if any(not (stage/name).exists() for name in names):raise ValueError('Missing figures')
    project=Path(plan['project_root']);target=project/'00_patch_size_tradeoff/result';(target/'metrics').mkdir(exist_ok=True);(target/'figs').mkdir(exist_ok=True)
    for p in records:shutil.copy2(p,target/'metrics'/p.name)
    for name in names:shutil.copy2(stage/name,target/'figs'/name)
    atomic_json(target/'current_run.json',dict(state='COMPLETED',n=2000,seeds=plan['seeds'],conditions=10,records=30,run_root=str(run),figures=names))
    atomic_json(run/'publication.json',dict(state='COMPLETED',figures=names,records=30))


def plot_clean(result_dir=RESULT_DIR,output_dir=FIG_DIR,caption=CAPTION):
    """00: 공격과 무관한 P별 Clean Accuracy 그림을 그린다."""
    Path(output_dir).mkdir(parents=True,exist_ok=True)
    plot_ca(collect_results(result_dir=result_dir),Path(output_dir)/'00_ca.png',caption)


def draw_all(result_dir,output_dir,caption=CAPTION):
    """00은 여기서, 01~04는 각 실험 파일로 그린다."""
    plot_clean(result_dir,output_dir,caption)
    for name in EXPERIMENTS:
        subprocess.run([sys.executable,str(HERE/(name+'.py')),'--stage','plot','--result-dir',str(result_dir),'--output-dir',str(output_dir),'--caption',caption],check=True)


def experiment_cli(doc,runs,plot):
    """실험 파일 공용 CLI: 그 실험 조건의 test shard만 실행하거나(test) 그림을 그린다(plot)."""
    parser=argparse.ArgumentParser(description=doc)
    parser.add_argument('--stage',choices=['test','plot'],default='plot')
    parser.add_argument('--run-root',type=Path);parser.add_argument('--task',type=int,help='이 실험 안에서의 shard 번호')
    parser.add_argument('--result-dir',type=Path,default=RESULT_DIR);parser.add_argument('--output-dir',type=Path,default=FIG_DIR)
    parser.add_argument('--caption',default=CAPTION)
    args=parser.parse_args()
    if args.stage=='plot':
        args.output_dir.mkdir(parents=True,exist_ok=True);plot(args);return
    if args.run_root is None or args.task is None:parser.error('test에는 --run-root와 --task가 필요합니다.')
    plan=load_plan(args.run_root);key=lambda c:(c['attack'],c['patch'],c['tag'])
    missing=set(runs)-{key(c) for c in plan['conditions']}
    if missing:raise ValueError(f'plan에 없는 조건: {sorted(missing)}')
    tasks=[t for t in plan['tasks'] if key(plan['conditions'][t['condition']]) in runs]
    if not 0<=args.task<len(tasks):parser.error(f'--task는 0~{len(tasks)-1}')
    test_shard(args.run_root,tasks[args.task]['index'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['freeze','validate','test','publish','plot'],required=True)
    parser.add_argument('--run-root',type=Path);parser.add_argument('--task',type=int,help='전체 600개 중 shard 번호')
    args=parser.parse_args()
    if args.stage=='plot':plot_clean()
    elif args.run_root is None:parser.error('--run-root가 필요합니다.')
    else:{'freeze':freeze,'validate':validate,'test':lambda run:test_shard(run,args.task),'publish':publish}[args.stage](args.run_root)
