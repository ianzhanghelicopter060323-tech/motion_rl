"""Independent read-only checks on real adapter records in a G1 M2-B diagnostic."""
import json,sys,torch
from pathlib import Path
from mud_GPU_env import probe_g1_mud as B
from mud_GPU_env.contact_diagnostics import MudContactTimeTracker,NonFootFallDetector
original=B.IsaacG1MudAdapter.step_and_apply
records={}
def observe(self,dt):
    rec=original(self,dt)
    mode=str(self.cfg.use_viscous_implicit_06kg)
    data=self.robot.data
    names=self.robot.body_names
    if mode not in records:
        records[mode]=[MudContactTimeTracker(self.num_envs,device=self.device),[]]
    tracker,rows=records[mode]
    cls=tracker.update(rec.wrench_out,dt)
    p=data.body_link_pos_w-self.env_origins[:,None,:]
    idx=[i for i,n in enumerate(names) if i not in self.foot_body_ids and not n.endswith('ankle_pitch_link')]
    fall=NonFootFallDetector().evaluate(p[:,names.index('pelvis')],data.body_link_quat_w[:,names.index('pelvis')],p[:,names.index('torso_link')],p[:,idx])
    assert not (cls.is_positive_support & cls.is_suction_only).any()
    assert not (cls.is_suction_only & (rec.wrench_out.F_suction_z>=0)).any()
    assert torch.equal(tracker.current_contact_time>0,cls.is_positive_support)
    rows.append([int(cls.is_submerged.sum()),int(cls.is_positive_support.sum()),int(cls.is_suction_only.sum()),int(fall.fallen.sum())])
    if all(len(r[1])==320 for r in records.values()) and len(records)==2:
        data_out={k:dict(zip(['immersed_foot_samples','support_foot_samples','suction_only_foot_samples','fall_steps'],map(sum,zip(*v[1])))) for k,v in records.items()}
        (base/'summary.json').write_text(json.dumps(data_out,indent=2))
    return rec
B.IsaacG1MudAdapter.step_and_apply=observe
base=Path(sys.argv[1])
base.mkdir(exist_ok=False)
height=json.load(open(sys.argv[2]))['root_z_touch_m']
B.run_probe_b_diag_subtask(out_json=base/'live.json',dt_val=.00125,root_z_touch=height)
summary={}
for k,(tracker,rows) in records.items():
    assert len(rows)==320
    summary[k]=dict(zip(['immersed_foot_samples','support_foot_samples','suction_only_foot_samples','fall_steps'],map(sum,zip(*rows))))
assert len(summary)==2
print('CHECKS',summary,flush=True)
(base/'summary.json').write_text(json.dumps(summary,indent=2))
