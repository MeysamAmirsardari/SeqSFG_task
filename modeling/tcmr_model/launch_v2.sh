#!/bin/zsh
cd /Users/eminent/Res/SeqSFG/modeling/tcmr_model
ML=/Applications/MATLAB_R2025b.app/bin/matlab
for n in co_sync_0 rand_sync_0 co_frozen_5 rand_frozen_5 co_frozen_10 rand_frozen_10 co_frozen_20 rand_frozen_20 co_frozen_40 rand_frozen_40 ref_sync_0 co_none_0 rand_none_0; do
  $ML -nodisplay -singleCompThread -batch "run_tcmr_model('$n', '_v2')" > logs_v2/$n.log 2>&1 &
done
wait
grep -H "done in\|Error" logs_v2/*.log
