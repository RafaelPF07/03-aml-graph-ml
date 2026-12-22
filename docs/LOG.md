# Work log

One entry per session, newest at the bottom. `/log` appends an entry for you.

Template:

## YYYY-MM-DD (session N, milestone Mx)
- Done:
- Numbers (metrics, run folders):
- My prediction vs result:
- Decisions / DECISIONS.md entry:
- Stuck on / open questions:
- Next:

---

## 2026-10-22 (scaffold)
- Done: project scaffolded by Claude. Plumbing implemented and tested; core modules are stubs
  with failing-by-design tests (xfail).
- Next: M0, then M1.

## 2026-12-22 (M0-M7, done by Claude at Rafael's request)
- Done: Claude wrote all core modules (DECISIONS.md D7), removed every xfail marker, downloaded the
  data from the PyG mirror, ran the experiments, and wrote the README and `docs/STUDY_NOTES.md`.
  Rafael did not write or predict anything in this entry.
- Data: 203,769 nodes, 234,355 edges, 4,545 illicit, 42,019 licit, 157,205 unknown. As expected.
  0 edges cross time steps.
- Why a random split inflates scores: it puts transactions of the same period, often the same
  activity, on both sides, so the model is tested on what it has already seen. The same forest
  scores PR-AUC 0.970 with a random split and 0.766 with the temporal one.
- Numbers (test PR-AUC, mean over seeds 42-44; all in `reports/results.md`): HGB 0.802, RF 0.766,
  GraphSAGE 0.621, GAT 0.530, scratch GCN 0.497, PyG GCN 0.464, logistic regression 0.211 (1 run).
  RF paper replication: F1 0.806 against the published 0.788.
- Prediction vs result: none was recorded before the runs. Rafael can still guess `rf_local` against
  `sage_local` before opening the table.
- Problems on the way: one commit (`cc0ef53`) had a broken `walkforward.py`; the next commit
  fixed it. A 1000-epoch GCN run was stopped at about epoch 400 because it was too slow (D9).
- Open questions: would labels from after step 43 repair the model? Would a wider GNN search close
  the gap? Why is the paper replication 0.018 above the paper?
- Added later the same day: forest seed variance traced to one block of 130 validation transactions
  (D16); README figures are now checked against the run files by `scripts/readme_numbers.py`.
- Next: Rafael works through `docs/STUDY_NOTES.md` section 8, then practises section 7 out loud.
