"""Evaluate or train on the opt-in simulator. Outputs never overwrite a run."""
import argparse, json, pathlib
import numpy as np
from fruit_ninja_env_v3 import FruitNinjaEnv, SimConfig, GreedySingleFruitBaseline, action_mode_from_space

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='*', default=[])
    p.add_argument('--offset', type=float, default=.03)
    p.add_argument('--latency', nargs=2,type=int,default=[2,2])
    p.add_argument('--separate-rng',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--slots',type=int,default=16)
    p.add_argument('--spacing',type=float,default=.06)
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--seed',type=int,default=2000)
    p.add_argument('--train',choices=['ppo','sac'])
    p.add_argument('--mode',choices=['discrete','continuous','target'],default='target')
    p.add_argument('--name')
    p.add_argument('--steps',type=int,default=200000)
    p.add_argument('--train-seed',type=int,default=0)
    p.add_argument('--device',default='cpu')
    p.add_argument('--stochastic',action='store_true')
    a=p.parse_args()
    if a.episodes<2 or not 0<=a.latency[0]<=a.latency[1]<=3: p.error('Need >=2 episodes and latency 0..3')
    cfg=SimConfig(n_slots=a.slots,offset_max=a.offset,latency_steps=tuple(a.latency),lookahead=.05*sum(a.latency)/2,separate_rng=a.separate_rng,bomb_spacing=a.spacing)
    def env(mode): return FruitNinjaEnv(sim=cfg,action_mode=mode)
    def evaluate(label,e,policy):
        rows=[]
        for seed in range(a.seed,a.seed+a.episodes):
            obs,_=e.reset(seed=seed); executed=empty=0
            original=e._execute_swipe
            def execute(p0,p1):
                nonlocal executed,empty
                r,n,b=original(p0,p1)
                executed+=1; empty+=int(n==0 and not b)
                return r,n,b
            e._execute_swipe=execute
            while True:
                obs,r,term,trunc,info=e.step(policy(obs))
                if term or trunc: break
            e._execute_swipe=original
            rows.append(dict(e.stats,executed=executed,empty=empty,spacing_fallbacks=e.spacing_fallbacks,generated=e.generated,generated_bombs=e.generated_bombs))
        result={k:round(float(np.mean([r[k] for r in rows])),3) for k in rows[0]}
        count=sum(r['executed'] for r in rows)
        result['empty_rate']=round(sum(r['empty'] for r in rows)/count,3) if count else None
        result['fruits_per_executed']=round(sum(r['fruits'] for r in rows)/count,3) if count else None
        result['score_se']=round(float(np.std([r['score'] for r in rows],ddof=1)/np.sqrt(len(rows))),3)
        print(label,json.dumps(result),flush=True); e.close(); return result
    from stable_baselines3.common.env_checker import check_env
    for mode in ('discrete','continuous','target'):
        test=env(mode); check_env(test, warn=True); test.close()
    print('config',json.dumps(vars(cfg)),flush=True)
    results={'greedy':evaluate('greedy',env('discrete'),GreedySingleFruitBaseline(cfg))}
    if a.models or a.train:
        from stable_baselines3 import PPO,SAC
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import VecNormalize
        from stable_baselines3.common.utils import set_random_seed
        import zipfile
        for path in a.models:
            zp=path if path.endswith('.zip') else path+'.zip'
            with zipfile.ZipFile(zp) as z: data=json.loads(z.read('data'))
            cls=PPO if 'n_epochs' in data else SAC
            model=cls.load(path,device=a.device)
            if model.observation_space.shape != env(action_mode_from_space(model.action_space)).observation_space.shape:
                p.error("Checkpoint observation shape incompatible with V3; train fresh models.")
            set_random_seed(a.seed)
            results[path]=evaluate(path,env(action_mode_from_space(model.action_space)),lambda o:model.predict(o,deterministic=not a.stochastic)[0])
        if a.train:
            if not a.name or (a.train=='sac' and a.mode=='discrete'): p.error('Training requires --name and compatible action mode')
            out=pathlib.Path(__file__).resolve().parent/'models'/'experiments_v3'/a.name; out.mkdir(parents=True,exist_ok=False)
            (out/'config.json').write_text(json.dumps({'sim':vars(cfg),'args':vars(a)},indent=2))
            v=make_vec_env(lambda:env(a.mode),n_envs=8 if a.train=='ppo' else 4,seed=a.train_seed)
            if a.train=='ppo':
                v=VecNormalize(v,norm_obs=False,norm_reward=True)
                model=PPO('MlpPolicy',v,n_steps=512,batch_size=512,n_epochs=10,ent_coef=.01,learning_rate=3e-4,gamma=.99,seed=a.train_seed,device=a.device,verbose=1)
            else:
                model=SAC('MlpPolicy',v,buffer_size=500000,learning_starts=10000,batch_size=256,tau=.005,gamma=.99,train_freq=1,gradient_steps=4,ent_coef='auto',learning_rate=3e-4,seed=a.train_seed,device=a.device,verbose=1)
            model.learn(total_timesteps=a.steps); model.save(out/'model')
            if a.train=='ppo': v.save(out/'vecnormalize.pkl')
            results['trained']=evaluate(a.name,env(a.mode),lambda o:model.predict(o,deterministic=not a.stochastic)[0]); v.close()
            (out/'results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__': main()
