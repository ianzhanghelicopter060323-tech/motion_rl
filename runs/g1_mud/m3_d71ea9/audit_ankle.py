import sys
import mud_GPU_env.eval_g1_mud as e
base=e.NonFootFallDetector.evaluate
kept=None
def audit(self,pelvis_rel,pelvis_q,torso_rel,nf_pos_rel):
 global kept
 f=sys._getframe(1).f_locals
 ids=f["non_foot_body_ids"]
 body=f["robot"].body_names
 if kept is None:
  kept=[i for i,k in enumerate(ids) if body[k] not in ('left_ankle_pitch_link','right_ankle_pitch_link')]
  print('EXCLUDED', [body[k] for i,k in enumerate(ids) if i not in kept],flush=True)
  assert len(kept)==len(ids)-2
 d=base(self,pelvis_rel,pelvis_q,torso_rel,nf_pos_rel[:,kept])
 if d.fallen[0].item():
  z=nf_pos_rel[0,:,2].tolist()
  print("TRIGGER",f["state"]["sim_time_s"],sorted((z[i],body[ids[i]]) for i in kept)[:3],flush=True)
 return d
e.NonFootFallDetector.evaluate=audit
sys.exit(e.main())
