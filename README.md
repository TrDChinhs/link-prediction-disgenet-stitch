# kg-rerank: retrieve-and-rerank link prediction on DisGeNET and STITCH

Clean, English version of the thesis model. Given a query node (a disease, a gene, a protein or a chemical), the model ranks every
candidate node on the other side of a two-sided graph to find missing edges. It uses **only the training edges of the graph
itself**: no names, text or outside data.

## Results on test (scored once per finished version)

Every test edge is asked in both directions. Other known true answers are filtered out. Ties get the **average** rank.

| Dataset | Model | MRR | H@1 | H@3 | H@5 | H@10 |
|---|---|---|---|---|---|---|
| DisGeNET (26,164 questions) | **kg-rerank** (10 practice worlds + Jaccard + rules) | **0.4709** | **0.4294** | **0.4851** | **0.5109** | **0.5478** |
| | BGF, paper (5 seeds, min ties) | 0.429 | 0.377 | – | – | 0.529 |
| | BGF, our rerun, seed 42 (min ties) | 0.3940 | 0.3352 | 0.4180 | 0.4564 | 0.5055 |
| | BGF, our rerun, seed 42 (average ties) | 0.3568 | 0.2982 | 0.3810 | 0.4194 | 0.4685 |
| STITCH (4,616 questions) | **kg-rerank** (10 practice worlds) | **0.7149** | **0.6681** | **0.7331** | **0.7621** | **0.8048** |
| | BGF, paper (5 seeds, min ties) | 0.702 | 0.657 | – | – | 0.795 |
| | BGF, our rerun (min ties) | 0.6935 | 0.6436 | 0.7123 | 0.7413 | 0.7870 |

The BGF paper reports only MRR, H@1 and H@10. BGF also uses 15,418 outside edges on DisGeNET and gives tied candidates the best
(minimum) rank, which favours it.

## How it works

1. **Profiles.** One ComplEx embedding (256 complex dimensions) per node, trained together with the votes of step 2. The votes
   are fixed during training, so the profile learns what the votes get wrong.
2. **Stage 1 (retrieve).** Score = profile score + similarity-weighted votes (three-step bridges query → known answer → b →
   candidate, weighted by surprise and by how much b resembles the query) − a small degree penalty. The top 500 candidates
   are kept. The six stage-1 knobs come from a Powell search on a practice world.
3. **Clue columns** for each of the 500 candidates: 16 base clues (stage-1 scores, path counts, profile similarity to the
   query's known answers, degrees, reverse-question scores), 4 Jaccard clues and 4 association-rule clues.
4. **Practice worlds.** Hide one tenth of the training edges (a fixed hash fold), rebuild everything from the other 90 %, and
   ask the hidden edges. Ten such worlds give the judges realistic training questions.
5. **Judges (rerank).** LightGBM LambdaRank. Judge 1 reads the clue columns. Judge 2 also reads "same top" columns: how much
   each candidate resembles judge 1's current top 5. Final score = z(judge 2) + μ · z(stage-1 score), with μ chosen on half A
   of valid.

Model selection: every choice is made on half A of valid; half B is scored once to confirm; test is scored once per finished version.

## Reproduce the reported test ranks (no training)

The saved model is small: `models/<dataset>/` holds the profile (68 MB for DisGeNET, 51 MB for STITCH) and the two judges
(23 MB / 16 MB as text). Prediction also needs the training graph.

```bash
pip install -r requirements.txt
python reproduce_test.py STITCH      # a few minutes on a laptop CPU
python reproduce_test.py DisGeNET    # about 1-3 hours on a laptop CPU
```

The script rebuilds the shortlist and all clue columns from the graph and the profile, applies the saved judges, and checks that
every test rank equals `results/<dataset>_test_ranks_reported.npy`. It exits with an error if a single rank differs.

## Train from scratch

```bash
python run_pipeline.py DisGeNET          # list steps
python run_pipeline.py DisGeNET run      # run missing steps, report half A of valid
python run_pipeline.py DisGeNET half-b   # once
python run_pipeline.py DisGeNET test     # once, for a finished version
```

Cost: DisGeNET needs 11 profiles × about 105 min on a T4 GPU, plus about 10 h of CPU for columns and judges. STITCH runs on a CPU
(11 profiles × about 48 min, plus about 1.7 h).

Check (STITCH, reusing the saved profiles): the 500-candidate shortlists and 16 clue columns of all 10 practice worlds and of
valid are bit-identical to the original run, and so is judge 1. The judges are not bit-identical from run to run: multi-threaded
LightGBM adds floats in a varying order, which can move the early-stopping point. One out-of-fold part stopped at 525 trees
instead of 946. Valid half A is 0.7256 (mu 2) against 0.7261 (mu 1.5) in the original run. Profile training was not re-run
here (it needs a GPU).

## Data

`configs/*.json` point to the data folders of the original research code (`../link_prediction/<dataset>/data/...`); edit
`data_dir` to wherever you keep the data. The research code itself (Vietnamese file names) is kept in this repository's history,
commit `6cba640`. Each folder needs
`nut_loader.txt` (one node name per line; the line number is the node id), `train.txt`, `valid.txt`, `test.txt` (tab-separated
`head relation tail`) and optionally `facts.txt` (side relations, used only to train profiles). The splits are those of the
BGF repository; the data is not redistributed here.

## Layout

| Path | Content | Research-code origin |
|---|---|---|
| `src/kgrerank/data.py` | load graph, practice worlds, questions, filters | `Code/dem_duong.py` |
| `src/kgrerank/graph.py` | training graph, bridge weights, similarity-weighted votes | `Code/bat_ngo.py`, `thu_nghiem/giong.py` |
| `src/kgrerank/profiles.py` | ComplEx profile, joint training with votes | `Code/ho_so.py`, `Code/hoc_chung.py` |
| `src/kgrerank/stage1.py` | top-500 shortlist, stage-1 knob search | `thu_nghiem/dem.py top`, `thu_nghiem/num_hoc.py` |
| `src/kgrerank/features.py` | base, Jaccard, rule and same-top columns | `dem.py cot`, `ban_top.py`, `canh_moi.py` |
| `src/kgrerank/judges.py` | feature rows, LambdaRank judges, out-of-fold scores, μ | `dem_mot.py`, `ban_top.py`, `nhieu_de.py`, `luat_nhe.py` |
| `src/kgrerank/metrics.py` | filtered rank with average ties, MRR / H@k, bootstrap CI | `Code/truy_vet.py`, `thu_nghiem/dem_gk.py` |
| `reproduce_test.py` | recompute test from the saved model | `chay_ban_chinh.py kiem` |
| `run_pipeline.py` | full training | `chay_ban_chinh.py chay` |

Vocabulary of the research code (Vietnamese) → this code: *thế giới giấu / giau* → practice world, *hồ sơ* → profile,
*phiếu* → votes, *vòng 1* → stage 1, *ứng viên* → candidate, *cột* → clue column, *giám khảo* → judge,
*bạn cùng top* → same top, *luật* → rules, *nửa A / B* → half A / B of valid.
