GAP 4.14 scripts that produce `core/group_files/matrices/<name>.g4` (irreps: class characters and
generator matrices) and `<name>.sub` (for every conjugacy class of subgroups H: |H| and the number of
H-invariant directions in each irrep). `export4.g` and `subgroups.g` expect G, NAME, DIMS to be set.

| key | GAP construction |
|---|---|
| BT, BO, BI | SmallGroup(24,3), (48,28), (120,5) |
| S108, S216, S648, S1080 | SmallGroup(108,15), (216,88), (648,532), (1080,260) |
| A5 | SmallGroup(60,5) |
| C4_A5 | SmallGroup(240,93) (Clement's fundamental is NOT faithful: kernel = centre C4; it is A5's 4-dim irrep) |
| A5_d_C8 | SmallGroup(480,217) |
| C4_6_S5 | SmallGroup(480,946) |
| SL2_9_d_C2 | SmallGroup(1440,4597) |
| SL2_9_d_C2_d_C2 | < 2.S6 inside Sp(4,3) (4-dim rep), i*1 > , see c2880b.g |
| 2_A7 | PerfectGroup(5040, 1) (run_2A7.g) |
| G6 | Sp(4,3) (run_G6.g) |

Each irrep pair is matched to groups.json by the multiset of (Re chi_F, Re chi_A, |C|) over classes;
for C4_A5 only a non-faithful 4-dim irrep matches.

`words.g` (needs G, NAME) writes `<NAME>.words`. It holds generators of one representative of every subgroup class, as words in `GeneratorsOfGroup(G)`. Run it in the same session as `export4.g` to be safe.

`c2880b.g` picks a maximal subgroup whose representative can change between sessions. So `SL2_9_d_C2_d_C2.g4` and `.words` were regenerated together, in one session, with `Read("mat/export4.g.noquit"); Read("w/words.g");`. `general_mf.subgroups` checks every closure against GAP's order, and the tests compare the (|H|, k_F, k_A) multiset with `.sub`.
