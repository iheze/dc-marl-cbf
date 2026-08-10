"""Scan experiment results and re-aggregate all data."""
import os, json, glob

base = 'experiment_results'

# Scan all env/method combinations
for env in sorted(os.listdir(base)):
    env_path = os.path.join(base, env)
    if not os.path.isdir(env_path) or env == 'logs':
        continue
    for method in sorted(os.listdir(env_path)):
        method_path = os.path.join(env_path, method)
        if not os.path.isdir(method_path):
            continue
        
        # Find seed dirs
        seed_dirs = sorted([d for d in os.listdir(method_path) if d.startswith('seed_')])
        has_agg = os.path.isfile(os.path.join(method_path, 'aggregated.json'))
        
        # Check each seed's status
        seed_info = []
        for sd in seed_dirs:
            sd_path = os.path.join(method_path, sd)
            meta_file = os.path.join(sd_path, 'metadata.json')
            eval_file = os.path.join(sd_path, 'eval_log.jsonl')
            error_file = os.path.join(sd_path, 'error.json')
            
            info = {'dir': sd}
            if os.path.exists(meta_file):
                with open(meta_file) as f:
                    meta = json.load(f)
                info['iters'] = meta.get('n_eval_entries', 0)
                info['time'] = meta.get('elapsed_seconds', 0)
            
            if os.path.exists(eval_file):
                with open(eval_file) as f:
                    lines = [l.strip() for l in f if l.strip()]
                if lines:
                    last = json.loads(lines[-1])
                    info['last_iter'] = last.get('iteration', 0)
                    info['success'] = last.get('success_rate', last.get('metrics', {}).get('success_rate', 'N/A'))
                    info['collision'] = last.get('collision_rate', last.get('metrics', {}).get('collision_rate', 'N/A'))
                    info['n_eval'] = len(lines)
            
            if os.path.exists(error_file):
                info['error'] = True
            
            seed_info.append(info)
        
        print(f"\n{env}/{method}: {len(seed_dirs)} seeds, aggregated={has_agg}")
        for si in seed_info:
            err = ' [ERROR]' if si.get('error') else ''
            print(f"  {si['dir']}: last_iter={si.get('last_iter','?')}, success={si.get('success','?')}%, "
                  f"collision={si.get('collision','?')}, n_eval={si.get('n_eval','?')}, "
                  f"time={si.get('time',0):.0f}s{err}")
