# Needs G, NAME, DIMS. For every conjugacy class of subgroups H: |H| and, for each irrep chi of degree in
# DIMS, the number of H-invariant directions <chi|_H, 1>. Also the class values of each chi for matching.
T := CharacterTable(G);; cl := ConjugacyClasses(T);;
chis := Filtered(Irr(T), x -> x[1] in DIMS);;
N := Lcm(List(Flat(List(chis, ValuesOfClassFunction)), Conductor));;
out := OutputTextFile(Concatenation("mat/", NAME, ".sub"), false);; SetPrintFormattingStatus(out, false);;
PrintTo(out, "N ", N, "\nsizes ", List(cl, Size), "\n");;
for x in chis do AppendTo(out, "chi ", x[1], " ", List(ValuesOfClassFunction(x), v -> CoeffsCyc(v, N)), "\n"); od;
for C in ConjugacyClassesSubgroups(G) do
  H := Representative(C);
  AppendTo(out, "H ", Size(H), " ", List(chis, x -> ScalarProduct(Restricted(x, CharacterTable(H)), TrivialCharacter(H))), "\n");
od;
CloseStream(out);; QUIT;
