# Needs G, NAME, DIMS. Writes mat/<NAME>.g4: class sizes, characters of the irreps of degree in DIMS
# (values on classes, CoeffsCyc over N) and Dixon matrices of the group generators for each.
T := CharacterTable(G);; cl := ConjugacyClasses(T);;
chis := Filtered(Irr(T), x -> x[1] in DIMS);;
gens := GeneratorsOfGroup(G);;
reps := List(chis, x -> IrreducibleRepresentationsDixon(G, x));;
imgs := List(reps, r -> List(gens, g -> g^r));;
N := Lcm(Concatenation(List(Flat(imgs), Conductor), List(Flat(List(chis, ValuesOfClassFunction)), Conductor)));;
out := OutputTextFile(Concatenation("mat/", NAME, ".g4"), false);; SetPrintFormattingStatus(out, false);;
PrintTo(out, "N ", N, "\nsizes ", List(cl, Size), "\nngens ", Length(gens), "\n");;
for k in [1..Length(chis)] do
  AppendTo(out, "chi ", chis[k][1], " ", List(ValuesOfClassFunction(chis[k]), x -> CoeffsCyc(x, N)), "\n");
  for g in imgs[k] do AppendTo(out, "gen ", List(Flat(g), x -> CoeffsCyc(x, N)), "\n"); od;
od;
CloseStream(out);;
