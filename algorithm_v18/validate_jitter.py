"""Validate the v1.5 witness on the new continuously jittered Stage-1 conditions."""
import gzip,json,time
from algorithm_v12.diagnose import freeze,save
from algorithm_v18.experiment import OUT,run_episode,summary,locked_manifest

SEEDS=tuple(range(816001,816065))

def main():
    if (OUT/"expert_jitter_validation.json").exists(): raise FileExistsError("expert jitter report already exists")
    episodes=[]; trace=OUT/"expert_jitter_traces.jsonl.gz"; started=time.perf_counter()
    with gzip.open(trace,"wt",encoding="utf-8") as stream:
        for i,seed in enumerate(SEEDS,1):
            episode,rows=run_episode(seed); episodes.append(episode)
            for r in rows:
                clean={k:(v.tolist() if hasattr(v,"tolist") else v) for k,v in r.items()}
                stream.write(json.dumps(dict(seed=seed,**clean),allow_nan=False)+"\n")
            if i%16==0: print(f"jittered expert {i}/64 {summary(episodes)}",flush=True)
    report=dict(lock=locked_manifest(),seeds=list(SEEDS),episodes=episodes,summary=summary(episodes),
        wall_seconds=time.perf_counter()-started,teacher="v1.5 static-empty direct-branch law; labels only",
        student_inference_uses_teacher=False,stage1_distance_jitter_m=.035,
        target_bearing_jitter_rad=.10,holdout_used=False)
    save(OUT/"expert_jitter_validation.json",report)
    print(json.dumps(report["summary"]),flush=True)

if __name__=="__main__": main()
