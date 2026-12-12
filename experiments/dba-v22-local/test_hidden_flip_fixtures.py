import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rwkv_hidden_flip_experiment as h

steady, steady_meta = h.build_fixtures("steady", 4, 45017, flip=False)
change, change_meta = h.build_fixtures("change", 4, 45017, flip=True)
h.verify_fixtures(steady, steady_meta)
h.verify_fixtures(change, change_meta)
print("verify OK; steady", len(steady), "change", len(change))
print("steady", steady[0].key, "masks", steady[0].gate_masks[:7],
      "readings", steady[0].readings[:7], steady_meta[0])
print("change", change[0].key, "masks", change[0].gate_masks[:7],
      "readings", change[0].readings[:7], change_meta[0])
print("change tail masks", change[0].gate_masks[-3:], "readings", change[0].readings[-3:])
print("switch frame", change[0].switch_ms // 50, "goal_before", change[0].goal_before)
